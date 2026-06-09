from __future__ import annotations

import argparse
import sys
from pathlib import Path

from app.graph import ShoppingAssistant


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Student scaffold CLI.")
    parser.add_argument("--question", help="Run one question through the graph.")
    parser.add_argument("--test-file", default="data/test.json", help="Path to test cases file.")
    parser.add_argument("--trace-file", default=None, help="Path to save trace log JSON for single question.")
    parser.add_argument("--batch", action="store_true", help="Run batch test on all test cases.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    
    # Nếu không có tham số nào được chọn, hiển thị help
    if not args.question and not args.batch:
        build_parser().print_help()
        sys.exit(0)
        
    assistant = ShoppingAssistant()

    if args.batch:
        test_file = Path(args.test_file)
        output_dir = assistant.settings.traces_dir
        
        print(f"Starting batch test using {test_file}...")
        print(f"Traces and summary will be saved in: {output_dir}\n")
        
        # Gọi run_batch với rebuild_index=True để nạp chính sách mới nhất
        summary = assistant.run_batch(test_file, output_dir, rebuild_index=True)
        
        print("=" * 50)
        print("BATCH EXECUTION SUMMARY")
        print("=" * 50)
        print(f"Total Cases Evaluated: {summary['summary']['total_cases']}")
        print(f"Routing Accuracy:      {summary['summary']['route_accuracy'] * 100:.2f}%")
        print(f"Status Accuracy:       {summary['summary']['status_accuracy'] * 100:.2f}%")
        print(f"Contains Accuracy:     {summary['summary']['contains_accuracy'] * 100:.2f}%")
        print(f"Avg Semantic Score:    {summary['summary'].get('avg_semantic_score', 'N/A')}")
        print("=" * 50)
        print(f"Summary JSON saved at: {output_dir / 'summary.json'}")
        
    elif args.question:
        trace_path = Path(args.trace_file) if args.trace_file else None
        print(f"Running question: '{args.question}'...\n")
        
        res = assistant.ask(args.question, trace_file=trace_path)
        
        print("=" * 50)
        print("FINAL RESPONSE")
        print("=" * 50)
        print(res["final_answer"])
        print("=" * 50)
        if "total_latency_ms" in res:
            print(f"Total Latency: {res['total_latency_ms']} ms")
            print("=" * 50)
        
        if trace_path:
            print(f"Trace log saved at: {trace_path}")


if __name__ == "__main__":
    main()
