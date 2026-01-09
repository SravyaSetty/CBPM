"""
Batch processing engine for CBPM anomaly detection.
Processes multiple files in parallel with progress tracking.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Any, List, Optional
from datetime import datetime
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp

import pandas as pd
import numpy as np
from tqdm import tqdm


class BatchProcessor:
    """
    Parallel batch processor for anomaly detection.
    """
    
    def __init__(
        self,
        dataset_name: str,
        max_workers: Optional[int] = None,
        threshold: Optional[float] = None
    ):
        """
        Initialize batch processor.
        
        Args:
            dataset_name: Dataset identifier
            max_workers: Maximum parallel workers (default: CPU count)
            threshold: Anomaly score threshold
        """
        self.dataset_name = dataset_name
        self.max_workers = max_workers or max(1, mp.cpu_count() - 1)
        self.threshold = threshold
        
        from config import PROJECT_ROOT
        self.project_root = PROJECT_ROOT
    
    def process_files(
        self,
        file_paths: List[Path],
        show_progress: bool = True
    ) -> Dict[str, Any]:
        """
        Process multiple files in parallel.
        
        Args:
            file_paths: List of CSV file paths to process
            show_progress: Whether to show progress bar
            
        Returns:
            Dictionary with batch results and summary
        """
        if not file_paths:
            return {
                "results": [],
                "summary": self._empty_summary(),
                "errors": []
            }
        
        start_time = datetime.now()
        results = []
        errors = []
        
        # Process files in parallel
        with ProcessPoolExecutor(max_workers=self.max_workers) as executor:
            # Submit all tasks
            future_to_file = {
                executor.submit(
                    self._process_single_file,
                    file_path
                ): file_path
                for file_path in file_paths
            }
            
            # Collect results with progress bar
            if show_progress:
                pbar = tqdm(
                    total=len(file_paths),
                    desc="Processing files",
                    unit="file"
                )
            
            for future in as_completed(future_to_file):
                file_path = future_to_file[future]
                
                try:
                    result = future.result()
                    results.append(result)
                except Exception as e:
                    errors.append({
                        "file": str(file_path),
                        "error": str(e)
                    })
                
                if show_progress:
                    pbar.update(1)
            
            if show_progress:
                pbar.close()
        
        end_time = datetime.now()
        processing_time = (end_time - start_time).total_seconds()
        
        # Generate summary
        summary = self._generate_summary(results, errors, processing_time)
        
        return {
            "results": results,
            "summary": summary,
            "errors": errors,
            "processing_time_seconds": processing_time
        }
    
    def _process_single_file(self, file_path: Path) -> Dict[str, Any]:
        """
        Process a single file (worker function).
        
        Args:
            file_path: Path to CSV file
            
        Returns:
            Prediction result with metadata
        """
        from predict_adaptive import predict_csv_adaptive
        
        result = predict_csv_adaptive(
            csv_path=file_path,
            dataset_name=self.dataset_name,
            threshold=self.threshold,
            include_explanation=False,  # Skip for batch processing
            include_uncertainty=True
        )
        
        # Add file metadata
        result["file_path"] = str(file_path)
        result["file_name"] = file_path.name
        result["processed_at"] = datetime.now().isoformat()
        
        return result
    
    def _generate_summary(
        self,
        results: List[Dict[str, Any]],
        errors: List[Dict[str, str]],
        processing_time: float
    ) -> Dict[str, Any]:
        """Generate batch processing summary."""
        if not results:
            return self._empty_summary()
        
        total_files = len(results) + len(errors)
        successful = len(results)
        failed = len(errors)
        
        # Count decisions
        faulty_count = sum(1 for r in results if r.get("decision") == "FAULTY")
        normal_count = successful - faulty_count
        
        # Count overrides
        override_count = sum(1 for r in results if r.get("decision_override", False))
        
        # Average anomalous fraction
        anom_fracs = [r.get("anomalous_fraction", 0) for r in results]
        avg_anom_frac = float(np.mean(anom_fracs)) if anom_fracs else 0.0
        
        # Fault type distribution
        fault_types = {}
        for r in results:
            if r.get("decision") == "FAULTY" and "fault_prediction" in r:
                fault = r["fault_prediction"].get("predicted_fault", "Unknown")
                fault_types[fault] = fault_types.get(fault, 0) + 1
        
        # Uncertainty distribution
        uncertainty_levels = {"LOW": 0, "MEDIUM": 0, "HIGH": 0, "VERY_HIGH": 0}
        for r in results:
            if "anomaly_uncertainty" in r:
                level = r["anomaly_uncertainty"].get("uncertainty_level", "UNKNOWN")
                if level in uncertainty_levels:
                    uncertainty_levels[level] += 1
        
        # Average confidence
        confidences = [
            r["fault_prediction"]["confidence"]
            for r in results
            if r.get("decision") == "FAULTY" and "fault_prediction" in r
        ]
        avg_confidence = float(np.mean(confidences)) if confidences else 0.0
        
        return {
            "total_files": total_files,
            "successful": successful,
            "failed": failed,
            "success_rate": successful / total_files if total_files > 0 else 0.0,
            "faulty_count": faulty_count,
            "normal_count": normal_count,
            "detection_rate": faulty_count / successful if successful > 0 else 0.0,
            "override_count": override_count,
            "override_rate": override_count / successful if successful > 0 else 0.0,
            "avg_anomalous_fraction": avg_anom_frac,
            "avg_confidence": avg_confidence,
            "fault_types": fault_types,
            "uncertainty_levels": uncertainty_levels,
            "processing_time_seconds": processing_time,
            "throughput_files_per_second": successful / processing_time if processing_time > 0 else 0.0
        }
    
    def _empty_summary(self) -> Dict[str, Any]:
        """Return empty summary structure."""
        return {
            "total_files": 0,
            "successful": 0,
            "failed": 0,
            "success_rate": 0.0,
            "faulty_count": 0,
            "normal_count": 0,
            "detection_rate": 0.0,
            "override_count": 0,
            "override_rate": 0.0,
            "avg_anomalous_fraction": 0.0,
            "avg_confidence": 0.0,
            "fault_types": {},
            "uncertainty_levels": {"LOW": 0, "MEDIUM": 0, "HIGH": 0, "VERY_HIGH": 0},
            "processing_time_seconds": 0.0,
            "throughput_files_per_second": 0.0
        }
    
    def process_dataset(
        self,
        dataset_root: Path,
        file_pattern: str = "*.csv",
        max_files: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        Process entire dataset.
        
        Args:
            dataset_root: Root directory of dataset
            file_pattern: File pattern to match (default: *.csv)
            max_files: Maximum number of files to process (None = all)
            
        Returns:
            Batch processing results
        """
        # Find all CSV files
        all_files = sorted(dataset_root.rglob(file_pattern))
        
        if max_files:
            all_files = all_files[:max_files]
        
        print(f"📁 Found {len(all_files)} files in {dataset_root.name}")
        
        return self.process_files(all_files)
    
    def save_results(
        self,
        results: Dict[str, Any],
        output_path: Optional[Path] = None
    ) -> Path:
        """
        Save batch results to JSON file.
        
        Args:
            results: Batch processing results
            output_path: Output file path (default: auto-generated)
            
        Returns:
            Path to saved results file
        """
        if output_path is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_dir = self.project_root / "logs" / "batch_results"
            output_dir.mkdir(parents=True, exist_ok=True)
            output_path = output_dir / f"batch_results_{timestamp}.json"
        
        # Prepare serializable results
        serializable = {
            "summary": results["summary"],
            "errors": results["errors"],
            "processing_time_seconds": results.get("processing_time_seconds", 0),
            "results": [
                {
                    "file_name": r.get("file_name"),
                    "decision": r.get("decision"),
                    "anomalous_fraction": r.get("anomalous_fraction"),
                    "predicted_fault": r.get("fault_prediction", {}).get("predicted_fault"),
                    "confidence": r.get("fault_prediction", {}).get("confidence"),
                    "uncertainty_level": r.get("anomaly_uncertainty", {}).get("uncertainty_level")
                }
                for r in results["results"]
            ]
        }
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(serializable, f, indent=2)
        
        print(f"✅ Results saved to: {output_path}")
        return output_path


def batch_predict_cli(
    dataset_root: str,
    dataset_name: str,
    max_files: Optional[int] = None,
    max_workers: Optional[int] = None
) -> None:
    """
    CLI interface for batch processing.
    
    Args:
        dataset_root: Path to dataset root directory
        dataset_name: Dataset identifier
        max_files: Maximum files to process (None = all)
        max_workers: Maximum parallel workers (None = auto)
    """
    from pathlib import Path
    
    dataset_path = Path(dataset_root)
    
    if not dataset_path.exists():
        print(f"❌ Dataset not found: {dataset_root}")
        return
    
    print(f"🚀 Starting batch processing...")
    print(f"   Dataset: {dataset_name}")
    print(f"   Root: {dataset_root}")
    print(f"   Workers: {max_workers or 'auto'}")
    print()
    
    processor = BatchProcessor(
        dataset_name=dataset_name,
        max_workers=max_workers
    )
    
    results = processor.process_dataset(
        dataset_root=dataset_path,
        max_files=max_files
    )
    
    # Print summary
    summary = results["summary"]
    print()
    print("=" * 60)
    print("📊 BATCH PROCESSING SUMMARY")
    print("=" * 60)
    print(f"Total files:          {summary['total_files']}")
    print(f"Successful:           {summary['successful']}")
    print(f"Failed:               {summary['failed']}")
    print(f"Success rate:         {summary['success_rate']:.1%}")
    print()
    print(f"Faulty files:         {summary['faulty_count']}")
    print(f"Normal files:         {summary['normal_count']}")
    print(f"Detection rate:       {summary['detection_rate']:.1%}")
    print(f"Adaptive overrides:   {summary['override_count']}")
    print()
    print(f"Avg anomalous frac:   {summary['avg_anomalous_fraction']:.2%}")
    print(f"Avg confidence:       {summary['avg_confidence']:.1%}")
    print()
    print(f"Processing time:      {summary['processing_time_seconds']:.2f}s")
    print(f"Throughput:           {summary['throughput_files_per_second']:.1f} files/sec")
    print("=" * 60)
    
    if summary['fault_types']:
        print()
        print("Detected Fault Types:")
        for fault, count in sorted(summary['fault_types'].items(), key=lambda x: x[1], reverse=True):
            print(f"  - {fault}: {count}")
    
    # Save results
    output_path = processor.save_results(results)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Batch process CBPM vibration data")
    parser.add_argument("dataset_root", help="Path to dataset root directory")
    parser.add_argument("dataset_name", help="Dataset identifier (e.g., 'data_day1')")
    parser.add_argument("--max-files", type=int, help="Maximum files to process")
    parser.add_argument("--max-workers", type=int, help="Maximum parallel workers")
    
    args = parser.parse_args()
    
    batch_predict_cli(
        dataset_root=args.dataset_root,
        dataset_name=args.dataset_name,
        max_files=args.max_files,
        max_workers=args.max_workers
    )
