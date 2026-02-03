"""
Extreme-scale Pushshift ZST Archive Processor with Zero Memory Overhead
"""
import zstandard as zstd
import json
import polars as pl
from pathlib import Path
from typing import Generator, Dict, Any
import logging
from concurrent.futures import ProcessPoolExecutor
import ray
import tempfile
import gc

logger = logging.getLogger(__name__)

class PushshiftIngestor:
    """Handles streaming decompression of terabyte-scale .zst archives"""
    
    def __init__(self, archive_path: str, max_workers: int = 4):
        self.archive_path = Path(archive_path)
        self.max_workers = max_workers
        self.decompressor = zstd.ZstdDecompressor()
        
    def stream_records(self) -> Generator[Dict[str, Any], None, None]:
        """Stream records from compressed archive with minimal memory"""
        try:
            with open(self.archive_path, 'rb') as fh:
                dctx = zstd.ZstdDecompressor(max_window_size=2147483648)
                with dctx.stream_reader(fh) as reader:
                    # Use text wrapper for line reading
                    text_stream = io.TextIOWrapper(reader, encoding='utf-8')
                    buffer = []
                    
                    for line in text_stream:
                        if line.strip():
                            try:
                                yield json.loads(line)
                            except json.JSONDecodeError:
                                logger.warning(f"Failed to parse line: {line[:100]}")
                                
                        # Force garbage collection every 100k records
                        if len(buffer) % 100000 == 0:
                            gc.collect()
                            
        except Exception as e:
            logger.error(f"Failed to stream archive: {e}")
            raise
    
    @ray.remote
    def process_chunk(self, chunk: list) -> pl.DataFrame:
        """Process chunk in parallel using Ray"""
        records = []
        for record in chunk:
            # Extract relevant fields
            processed = {
                'id': record.get('id'),
                'created_utc': record.get('created_utc'),
                'subreddit': record.get('subreddit'),
                'title': record.get('title'),
                'selftext': record.get('selftext'),
                'score': record.get('score'),
                'num_comments': record.get('num_comments'),
                'upvote_ratio': record.get('upvote_ratio')
            }
            records.append(processed)
        
        return pl.DataFrame(records)
    
    def ingest_to_parquet(self, output_path: str, batch_size: int = 10000):
        """Ingest and save as partitioned Parquet files"""
        output_path = Path(output_path)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Initialize Ray
        ray.init(ignore_reinit_error=True)
        
        batch = []
        file_counter = 0
        
        for record in self.stream_records():
            batch.append(record)
            
            if len(batch) >= batch_size:
                # Process batch in parallel
                future = self.process_chunk.remote(batch.copy())
                df = ray.get(future)
                
                # Save to parquet
                df.write_parquet(
                    output_path / f"batch_{file_counter:06d}.parquet",
                    compression='zstd'
                )
                
                batch.clear()
                file_counter += 1
                logger.info(f"Processed {file_counter * batch_size} records")
        
        # Process remaining records
        if batch:
            future = self.process_chunk.remote(batch)
            df = ray.get(future)
            df.write_parquet(
                output_path / f"batch_{file_counter:06d}.parquet",
                compression='zstd'
            )
        
        ray.shutdown()
        logger.info(f"Ingestion complete. Files saved to {output_path}")
    
    def filter_culinary_subreddits(self, df: pl.DataFrame) -> pl.DataFrame:
        """Filter for culinary/food-related subreddits"""
        culinary_keywords = [
            'food', 'cooking', 'recipes', 'baking', 'chef', 'eat',
            'nutrition', 'meal', 'dish', 'cuisine', 'restaurant'
        ]
        
        pattern = '|'.join(culinary_keywords)
        return df.filter(
            pl.col('subreddit').str.contains(pattern, case=False)
        )