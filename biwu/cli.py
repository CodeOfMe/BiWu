"""CLI for BiWu (比武) with unified flags and multi-backend support."""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys

from .__version__ import __version__
from .backends import GGUFBackend, HuggingFaceBackend, ModelScopeBackend, OllamaBackend
from .core import (
    Backend,
    BenchmarkCategory,
    detect_gpus,
    filter_models_by_vram,
    get_total_free_vram,
    list_all_benchmarks,
    run_benchmarks_on_model,
)


def _get_llm_benchmarks() -> list[str]:
    from .benchmarks.arc import ARCChallengeBenchmark, ARCEasyBenchmark
    from .benchmarks.bbh import BBHBenchmark
    from .benchmarks.ceval_cmmlu import CEvalBenchmark, CMMLUBenchmark
    from .benchmarks.gsm8k import GSM8KBenchmark
    from .benchmarks.hellaswag import HellaSwagBenchmark
    from .benchmarks.humaneval import HumanEvalBenchmark
    from .benchmarks.mmlu import MMLUBenchmark, MMLUProBenchmark
    from .benchmarks.truthfulqa import TruthfulQAMC1Benchmark, TruthfulQAMC2Benchmark

    return [
        MMLUBenchmark().name(), MMLUProBenchmark().name(),
        HellaSwagBenchmark().name(), ARCEasyBenchmark().name(),
        ARCChallengeBenchmark().name(), GSM8KBenchmark().name(),
        TruthfulQAMC1Benchmark().name(), TruthfulQAMC2Benchmark().name(),
        CEvalBenchmark().name(), CMMLUBenchmark().name(),
        HumanEvalBenchmark().name(), BBHBenchmark().name(),
    ]


def _get_embedding_benchmarks() -> list[str]:
    from .benchmarks.mteb import (
        CMTEBBenchmark,
        EmbeddingClassificationBenchmark,
        EmbeddingClusteringBenchmark,
        EmbeddingRetrievalBenchmark,
        EmbeddingSTSBenchmark,
    )
    return [
        EmbeddingClassificationBenchmark().name(), EmbeddingClusteringBenchmark().name(),
        EmbeddingRetrievalBenchmark().name(), EmbeddingSTSBenchmark().name(),
        CMTEBBenchmark().name(),
    ]


def _get_reranking_benchmarks() -> list[str]:
    from .benchmarks.reranking import (
        EmbeddingRerankingBenchmark,
        LLMListwiseRerankingBenchmark,
        LLMRerankingBenchmark,
    )
    return [
        LLMRerankingBenchmark().name(), EmbeddingRerankingBenchmark().name(),
        LLMListwiseRerankingBenchmark().name(),
    ]


def _ensure_benchmarks_loaded():
    import biwu.benchmarks.arc  # noqa: F401
    import biwu.benchmarks.bbh  # noqa: F401
    import biwu.benchmarks.ceval_cmmlu  # noqa: F401
    import biwu.benchmarks.gsm8k  # noqa: F401
    import biwu.benchmarks.hellaswag  # noqa: F401
    import biwu.benchmarks.humaneval  # noqa: F401
    import biwu.benchmarks.mmlu  # noqa: F401
    import biwu.benchmarks.mteb  # noqa: F401
    import biwu.benchmarks.reranking  # noqa: F401
    import biwu.benchmarks.truthfulqa  # noqa: F401


def _create_backend(backend: str, host: str = "http://localhost:11434", **kwargs) -> Backend:
    if backend == "ollama":
        return OllamaBackend(host=host)
    elif backend == "gguf":
        return GGUFBackend(**kwargs)
    elif backend == "modelscope":
        return ModelScopeBackend(**kwargs)
    elif backend == "huggingface":
        return HuggingFaceBackend(**kwargs)
    else:
        raise ValueError(f"Unknown backend: {backend}. Use: ollama, gguf, modelscope, huggingface")


def run_cli() -> None:
    _ensure_benchmarks_loaded()

    parent_parser = argparse.ArgumentParser(add_help=False)
    parent_parser.add_argument("-v", "--verbose", action="store_true")
    parent_parser.add_argument("-o", "--output", type=str, default=None)
    parent_parser.add_argument("--json", action="store_true")
    parent_parser.add_argument("-q", "--quiet", action="store_true")

    parser = argparse.ArgumentParser(
        prog="biwu",
        description="BiWu (比武) - Comprehensive benchmark suite for LLM, embedding, and reranking models",
        parents=[parent_parser],
    )
    parser.add_argument("-V", "--version", action="version", version=f"%(prog)s {__version__}")

    subparsers = parser.add_subparsers(dest="command")

    list_parser = subparsers.add_parser("list", parents=[parent_parser])
    list_parser.add_argument("type", choices=["benchmarks", "models", "gpu"])
    list_parser.add_argument("--category", choices=["llm", "embedding", "reranking", "all"], default="all")
    list_parser.add_argument("--gpu-only", action="store_true")
    list_parser.add_argument("--backend", choices=["ollama", "gguf", "modelscope", "huggingface"], default="ollama")
    list_parser.add_argument("--host", type=str, default="http://localhost:11434")

    gpu_parser = subparsers.add_parser("gpu", parents=[parent_parser])
    gpu_parser.add_argument("--vram", type=float, default=None)
    gpu_parser.add_argument("--host", type=str, default="http://localhost:11434")

    run_parser = subparsers.add_parser("run", parents=[parent_parser])
    run_parser.add_argument("-m", "--models", nargs="+", required=True)
    run_parser.add_argument("-b", "--benchmarks", nargs="+", default=None)
    run_parser.add_argument("--category", choices=["llm", "embedding", "reranking", "all"], default="all")
    run_parser.add_argument("--backend", choices=["ollama", "gguf", "modelscope", "huggingface"], default="ollama")
    run_parser.add_argument("--host", type=str, default="http://localhost:11434")
    run_parser.add_argument("-n", "--num-samples", type=int, default=0)
    run_parser.add_argument("--gpu-only", action="store_true")
    run_parser.add_argument("--n-gpu-layers", type=int, default=-1)

    suite_parser = subparsers.add_parser("suite", parents=[parent_parser])
    suite_parser.add_argument("-m", "--models", nargs="+", required=False)
    suite_parser.add_argument("--category", choices=["llm", "embedding", "reranking", "full"], default="full")
    suite_parser.add_argument("--backend", choices=["ollama", "gguf", "modelscope", "huggingface"], default="ollama")
    suite_parser.add_argument("--host", type=str, default="http://localhost:11434")
    suite_parser.add_argument("-n", "--num-samples", type=int, default=0)
    suite_parser.add_argument("--gpu-only", action="store_true")
    suite_parser.add_argument("--n-gpu-layers", type=int, default=-1)

    auto_parser = subparsers.add_parser("auto", parents=[parent_parser])
    auto_parser.add_argument("--backend", choices=["ollama", "gguf", "modelscope", "huggingface"], default="ollama")
    auto_parser.add_argument("--host", type=str, default="http://localhost:11434")
    auto_parser.add_argument("--vram", type=float, default=None)
    auto_parser.add_argument("-n", "--num-samples", type=int, default=0)
    auto_parser.add_argument("--no-confirm", action="store_true")
    auto_parser.add_argument("--n-gpu-layers", type=int, default=-1)

    args = parser.parse_args()

    if args.quiet:
        logging.getLogger().setLevel(logging.WARNING)
    elif args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    else:
        logging.getLogger().setLevel(logging.INFO)

    if args.command is None:
        parser.print_help()
        sys.exit(0)

    handlers = {"list": _handle_list, "run": _handle_run, "suite": _handle_suite, "gpu": _handle_gpu, "auto": _handle_auto}
    handlers[args.command](args)


def _handle_list(args):
    if args.type == "benchmarks":
        benchmarks = list_all_benchmarks()
        if args.category != "all":
            cat_map = {"llm": BenchmarkCategory.LLM, "embedding": BenchmarkCategory.EMBEDDING, "reranking": BenchmarkCategory.RERANKING}
            cat = cat_map.get(args.category)
            benchmarks = [b for b in benchmarks if b["category"] == cat.value]
        if args.json or args.output:
            _output(benchmarks, args)
        else:
            from rich.console import Console
            from rich.table import Table
            console = Console()
            table = Table(title="Available Benchmarks")
            table.add_column("Name", style="cyan")
            table.add_column("Category", style="green")
            table.add_column("Description")
            table.add_column("Reference", style="dim")
            for b in benchmarks:
                table.add_row(b["name"], b["category"], b["description"], b["reference"])
            console.print(table)
    elif args.type in ("models", "gpu"):
        backend = _create_backend(args.backend, host=args.host)
        models = backend.list_models()
        if not models:
            print("No models found.")
            return
        if args.type == "gpu" or getattr(args, "gpu_only", False):
            free_vram = get_total_free_vram()
            models = filter_models_by_vram(models, free_vram)
            _print_gpu_info()
        if args.json or args.output:
            _output([m.to_dict() for m in models], args)
        else:
            from rich.console import Console
            from rich.table import Table
            console = Console()
            table = Table(title="Available Models")
            table.add_column("Name", style="cyan")
            table.add_column("Type", style="green")
            table.add_column("Backend")
            table.add_column("Params")
            table.add_column("Quant")
            table.add_column("Est. VRAM", style="yellow")
            for m in models:
                table.add_row(m.name, m.model_type.value, m.backend_type.value, m.parameter_count, m.quantization,
                              f"{m.estimated_vram_gb:.1f}G" if m.estimated_vram_gb > 0 else "N/A")
            console.print(table)
        backend.close()


def _print_gpu_info():
    gpus = detect_gpus()
    if gpus:
        from rich.console import Console
        from rich.table import Table
        console = Console()
        table = Table(title="GPU Information")
        table.add_column("GPU", style="green")
        table.add_column("Total VRAM")
        table.add_column("Free VRAM")
        for g in gpus:
            table.add_row(g.name, f"{g.total_vram_gb:.1f} GB", f"{g.free_vram_gb:.1f} GB")
        console.print(table)


def _handle_gpu(args):
    from .api import gpu_info
    result = gpu_info(host=args.host if hasattr(args, "host") else "http://localhost:11434")
    if not result.success:
        print(f"Error: {result.error}")
        return
    if args.json or args.output:
        _output(result.data, args)
        return
    data = result.data
    from rich.console import Console
    from rich.table import Table
    console = Console()
    if data["gpus"]:
        table = Table(title="GPU Information")
        table.add_column("GPU", style="green")
        table.add_column("Total VRAM")
        table.add_column("Free VRAM")
        for g in data["gpus"]:
            table.add_row(g["name"], f"{g['total_vram_gb']:.1f} GB", f"{g['free_vram_gb']:.1f} GB")
        console.print(table)
    console.print(f"\nTotal VRAM: [bold]{data['total_vram_gb']:.1f} GB[/bold]  Free: [bold green]{data['free_vram_gb']:.1f} GB[/bold green]\n")
    fitable = data["gpu_fitable_models"]
    if fitable:
        table = Table(title="[bold green]Models That Fit in VRAM[/bold green]")
        table.add_column("Name", style="cyan")
        table.add_column("Type", style="green")
        table.add_column("Params")
        table.add_column("Est. VRAM", style="yellow")
        for m in fitable:
            table.add_row(m["name"], m["type"], m.get("parameter_count", ""), f"{m['estimated_vram_gb']:.1f} GB")
        console.print(table)
    offload = data["offload_required_models"]
    if offload:
        table = Table(title="[bold red]Models Requiring CPU Offload[/bold red]")
        table.add_column("Name", style="cyan")
        table.add_column("Est. VRAM", style="red")
        for m in offload:
            table.add_row(m["name"], f"{m['estimated_vram_gb']:.1f} GB")
        console.print(table)


def _handle_run(args):
    backend = _create_backend(args.backend, host=args.host, n_gpu_layers=getattr(args, "n_gpu_layers", -1))
    models = list(args.models)
    if getattr(args, "gpu_only", False):
        all_models = backend.list_models()
        fitable = filter_models_by_vram(all_models)
        models = [m.name for m in fitable] if fitable else models
    benchmark_names = args.benchmarks or _benchmarks_for_category(args.category)
    all_results = []
    for model in models:
        if not args.quiet:
            print(f"\n{'=' * 60}\nRunning benchmarks on: {model} (via {args.backend})\n{'=' * 60}")
        suite = run_benchmarks_on_model(backend, benchmark_names, model, args.num_samples)
        all_results.append(suite)
        if not args.quiet and not args.json:
            _print_results_table(suite)
    _output([r.to_dict() for r in all_results], args)
    backend.close()


def _handle_suite(args):
    backend = _create_backend(args.backend, host=args.host, n_gpu_layers=getattr(args, "n_gpu_layers", -1))
    models = list(args.models) if args.models else []
    if getattr(args, "gpu_only", False):
        fitable = filter_models_by_vram(backend.list_models())
        models = [m.name for m in fitable] if fitable else models
    if not models:
        print("No models. Use -m or --gpu-only.")
        backend.close()
        return
    category = "all" if args.category == "full" else args.category
    benchmark_names = _benchmarks_for_category(category)
    all_results = []
    for model in models:
        if not args.quiet:
            print(f"\n{'=' * 60}\nSuite on: {model} (via {args.backend})\n{'=' * 60}")
        suite = run_benchmarks_on_model(backend, benchmark_names, model, args.num_samples)
        all_results.append(suite)
        if not args.quiet and not args.json:
            _print_results_table(suite)
    _output([r.to_dict() for r in all_results], args)
    backend.close()


def _handle_auto(args):
    console_out = not args.quiet and not args.json
    if console_out:
        from rich.console import Console
        console = Console()
        console.print("\n[bold cyan]=== BiWu (比武) Auto Benchmark ===[/bold cyan]\n")

    detect_gpus()
    if console_out:
        _print_gpu_info()

    free_vram = get_total_free_vram()
    if args.vram is not None:
        free_vram = int(args.vram * 1024**3)
    free_vram_gb = free_vram / (1024**3) if free_vram > 0 else 0.0

    backend = _create_backend(args.backend, host=args.host, n_gpu_layers=getattr(args, "n_gpu_layers", -1))
    all_models = backend.list_models()
    if not all_models:
        print("No models found.")
        backend.close()
        return

    if args.no_confirm:
        selected = [m for m in all_models if m.estimated_vram_gb > 0 and m.estimated_vram_gb <= free_vram_gb]
        if not selected:
            selected = all_models
        if console_out:
            console.print(f"\n[Auto] Selected {len(selected)} model(s): {', '.join(m.name for m in selected)}")
    else:
        selected = _interactive_select_models(all_models, free_vram_gb)

    if not selected:
        if console_out:
            console.print("[yellow]No models selected.[/yellow]")
        backend.close()
        return

    if console_out:
        for m in selected:
            bench_list = _get_applicable_benchmarks(m)
            console.print(f"  [cyan]{m.name}[/cyan] ({m.model_type.value}, {m.backend_type.value}) - {len(bench_list)} benchmark(s)")

    all_results = []
    for m in selected:
        bench_list = _get_applicable_benchmarks(m)
        if console_out:
            console.print(f"\n{'=' * 60}\n[bold]{len(bench_list)} benchmark(s) on: {m.name}[/bold]\n{'=' * 60}")
        suite = run_benchmarks_on_model(backend, bench_list, m.name, args.num_samples)
        all_results.append(suite)
        if console_out and not args.json:
            _print_results_table(suite)

    _output([r.to_dict() for r in all_results], args)
    backend.close()


def _benchmarks_for_category(category: str) -> list[str]:
    if category == "llm":
        return _get_llm_benchmarks()
    elif category == "embedding":
        return _get_embedding_benchmarks()
    elif category == "reranking":
        return _get_reranking_benchmarks()
    return [b["name"] for b in list_all_benchmarks()]


def _get_applicable_benchmarks(model_info) -> list[str]:
    if model_info.model_type.value == "llm":
        return _get_llm_benchmarks()
    elif model_info.model_type.value == "embedding":
        return _get_embedding_benchmarks()
    elif model_info.model_type.value == "reranking":
        return _get_reranking_benchmarks()
    return [b["name"] for b in list_all_benchmarks()]


def _interactive_select_models(models: list, free_vram_gb: float) -> list:
    from rich.console import Console
    from rich.table import Table
    console = Console()
    console.print(f"\n[bold]Available models[/bold] (Free VRAM: [green]{free_vram_gb:.1f} GB[/green])\n")
    table = Table(show_lines=True)
    table.add_column("#", style="dim", width=4)
    table.add_column("Name", style="cyan")
    table.add_column("Type", style="green")
    table.add_column("Backend")
    table.add_column("Params")
    table.add_column("Est. VRAM", style="yellow")
    table.add_column("Fits?", width=6)
    for i, m in enumerate(models):
        fits = m.estimated_vram_gb > 0 and m.estimated_vram_gb <= free_vram_gb
        fits_str = "[green]Y[/green]" if fits else ("[red]N[/red]" if m.estimated_vram_gb > 0 else "?")
        table.add_row(str(i + 1), m.name, m.model_type.value, m.backend_type.value,
                      m.parameter_count, f"{m.estimated_vram_gb:.1f}G" if m.estimated_vram_gb > 0 else "N/A", fits_str)
    console.print(table)
    default_idx = [str(i + 1) for i, m in enumerate(models) if m.estimated_vram_gb > 0 and m.estimated_vram_gb <= free_vram_gb]
    console.print(f"\n[bold]Select models[/bold] (e.g. 1,3,5 or 1-3). Default [green]{','.join(default_idx) or 'none'}[/green]. all/gpu/q")
    try:
        user_input = input("Your choice: ").strip()
    except (EOFError, KeyboardInterrupt):
        console.print("\nAborted.")
        return []
    if user_input.lower() in ("q", "quit"):
        return []
    if user_input.lower() == "all":
        return models
    if user_input.lower() == "gpu" or user_input == "":
        return [m for m in models if m.estimated_vram_gb > 0 and m.estimated_vram_gb <= free_vram_gb]
    indices = []
    for part in re.split(r"[,\s]+", user_input):
        if "-" in part:
            try:
                s, e = part.split("-", 1)
                indices.extend(range(int(s), int(e) + 1))
            except ValueError:
                pass
        elif part.isdigit():
            indices.append(int(part))
    return [models[i - 1] for i in indices if 1 <= i <= len(models)]


def _print_results_table(suite):
    from rich.console import Console
    from rich.table import Table
    console = Console()
    table = Table(title=f"Results: {suite.model_name}")
    table.add_column("Benchmark", style="cyan")
    table.add_column("Metric", style="green")
    table.add_column("Value", style="bold")
    table.add_column("Samples")
    table.add_column("Time (s)")
    for r in suite.results:
        table.add_row(r.benchmark_name, r.metric_name, f"{r.metric_value:.4f}", str(r.num_samples), f"{r.elapsed_seconds:.2f}")
    console.print(table)


def _output(data, args):
    json_str = json.dumps(data, indent=2, ensure_ascii=False)
    if args.output:
        from pathlib import Path
        Path(args.output).write_text(json_str, encoding="utf-8")
        if not args.quiet:
            print(f"Results written to {args.output}")
    elif args.json:
        print(json_str)