#!/usr/bin/env python3
"""
azure_test.py — Step-by-step Azure OpenAI setup verification for SmartChunk
=============================================================================

Run this script to diagnose your Azure OpenAI setup before running the full
test suite. Each step is numbered and shows a clear PASS / FAIL result.

Usage:
    python azure_test.py

Or with explicit credentials (overrides env vars):
    python azure_test.py \
        --endpoint  https://myco.openai.azure.com \
        --deployment gpt-4o-prod \
        --key        YOUR_API_KEY \
        --version    2024-02-01
"""

import argparse
import json
import os
import sys
import textwrap
import time


# ── Colour helpers ─────────────────────────────────────────────────────────────

def _supports_colour():
    return hasattr(sys.stdout, "isatty") and sys.stdout.isatty()

def green(s):  return f"\033[32m{s}\033[0m" if _supports_colour() else s
def red(s):    return f"\033[31m{s}\033[0m" if _supports_colour() else s
def yellow(s): return f"\033[33m{s}\033[0m" if _supports_colour() else s
def bold(s):   return f"\033[1m{s}\033[0m"  if _supports_colour() else s
def dim(s):    return f"\033[2m{s}\033[0m"  if _supports_colour() else s

PASS = green("  PASS")
FAIL = red("  FAIL")
SKIP = yellow("  SKIP")


def header(title: str):
    print()
    print(bold("=" * 60))
    print(bold(f"  {title}"))
    print(bold("=" * 60))


def step(n: int, title: str):
    print(f"\n{bold(f'Step {n}:')} {title}")


def ok(msg: str):
    print(f"{PASS}  {msg}")


def fail(msg: str):
    print(f"{FAIL}  {msg}")


def info(msg: str):
    print(f"        {dim(msg)}")


# ── Step implementations ───────────────────────────────────────────────────────

def step1_check_packages() -> bool:
    step(1, "Check required packages")

    results = {}
    packages = {
        "tiktoken":  ("tiktoken",     "pip install tiktoken"),
        "openai":    ("openai",       "pip install openai"),
        "smartchunk":("smartchunk",   "pip install smartchunk  OR  PYTHONPATH=. python ..."),
    }
    optional = {
        "azure-identity": ("azure.identity", "pip install azure-identity  (only for Managed Identity auth)"),
    }

    all_ok = True
    for name, (module, install) in packages.items():
        try:
            __import__(module)
            ok(f"{name} installed")
            results[name] = True
        except ImportError:
            fail(f"{name} NOT installed — run:  {install}")
            results[name] = False
            all_ok = False

    for name, (module, install) in optional.items():
        try:
            __import__(module)
            ok(f"{name} installed (optional)")
        except ImportError:
            print(f"{SKIP}  {name} not installed (optional — {install})")

    return all_ok


def step2_check_env_vars(endpoint, deployment, api_key, api_version) -> bool:
    step(2, "Check Azure OpenAI credentials")

    checks = [
        ("Endpoint",    endpoint,    "AZURE_OPENAI_ENDPOINT",    "https://myco.openai.azure.com"),
        ("Deployment",  deployment,  "AZURE_OPENAI_DEPLOYMENT",  "gpt-4o-prod"),
        ("API Key",     api_key,     "AZURE_OPENAI_API_KEY",     "sk-..."),
        ("API Version", api_version, "AZURE_OPENAI_API_VERSION", "2024-02-01 (using default)"),
    ]

    all_ok = True
    for label, value, env_var, example in checks:
        if value:
            display = value[:8] + "..." if label == "API Key" and len(value) > 8 else value
            ok(f"{label}: {display}")
        else:
            if label == "API Version":
                ok(f"{label}: 2024-02-01 (default)")
            else:
                fail(f"{label} not set — export {env_var}='{example}'")
                all_ok = False

    return all_ok


def step3_import_smartchunk() -> bool:
    step(3, "Import SmartChunk provider")
    try:
        from smartchunk import AzureOpenAIProvider, ChunkingConfig, ChunkingPipeline
        from smartchunk.providers import list_providers
        ok("smartchunk imports successful")
        providers = list_providers()
        ok(f"Available providers: {providers}")
        assert "azure_openai" in providers
        ok("azure_openai is registered in the provider registry")
        return True
    except Exception as e:
        fail(f"Import failed: {e}")
        return False


def step4_build_provider(endpoint, deployment, api_key, api_version) -> object | None:
    step(4, "Build AzureOpenAIProvider instance")
    try:
        from smartchunk import AzureOpenAIProvider
        provider = AzureOpenAIProvider(
            deployment=deployment,
            endpoint=endpoint,
            api_key=api_key,
            api_version=api_version,
            max_tokens=256,
            temperature=0.0,
            timeout=30.0,
        )
        ok(f"Provider created: {provider!r}")
        return provider
    except ImportError as e:
        fail(f"Missing dependency: {e}")
        info("Run: pip install openai")
        return None
    except ValueError as e:
        fail(f"Configuration error: {e}")
        return None
    except Exception as e:
        fail(f"Unexpected error: {e}")
        return None


def step5_simple_completion(provider) -> bool:
    step(5, "Test simple API completion")
    info("Sending a minimal completion request to Azure OpenAI...")
    try:
        t0 = time.time()
        response = provider.complete(
            system="You are a helpful assistant. Reply in exactly one sentence.",
            user="Say the word 'hello' and nothing else.",
        )
        elapsed = time.time() - t0
        ok(f"Response received in {elapsed:.1f}s")
        ok(f"Response text: {response!r}")
        return True
    except Exception as e:
        fail(f"API call failed: {e}")
        info("Common causes:")
        info("  • Invalid API key or endpoint URL")
        info("  • Deployment name does not exist in your Azure resource")
        info("  • Network / firewall blocking outbound HTTPS to Azure")
        info("  • API version not supported by your deployment")
        return False


def step6_json_completion(provider) -> bool:
    step(6, "Test JSON-format completion (required for agentic chunking)")
    info("Verifying the model can return valid JSON...")
    try:
        response = provider.complete(
            system=(
                'Respond ONLY with valid JSON in exactly this format, '
                'no markdown, no extra text:\n'
                '{"chunks": [{"text": "example text", "rationale": "example reason"}]}'
            ),
            user='Split this into one chunk: "Hello world."',
        )
        from smartchunk.chunkers.agentic import _clean_json
        cleaned = _clean_json(response)
        data = json.loads(cleaned)
        assert "chunks" in data
        assert isinstance(data["chunks"], list)
        ok(f"Valid JSON returned with {len(data['chunks'])} chunk(s)")
        info(f"Raw response: {response[:120]!r}")
        return True
    except json.JSONDecodeError as e:
        fail(f"Response was not valid JSON: {e}")
        info(f"Raw response: {response[:200]!r}")
        info("gpt-35-turbo often returns malformed JSON; SmartChunk's repair layer will")
        info("handle common cases, but gpt-4o or gpt-4-turbo give more reliable results.")
        info("Step 7+ will still work via the JSON repair and fallback mechanism.")
        return False  # soft fail — pipeline will still function via repair
    except Exception as e:
        fail(f"Error: {e}")
        return False


def step7_agentic_chunking(provider) -> bool:
    step(7, "Test full agentic chunking pipeline")
    sample = textwrap.dedent("""\
        # Introduction to Neural Networks

        Neural networks are computational models inspired by the human brain.
        They consist of layers of interconnected nodes that process information.
        Each connection has a weight that is adjusted during training.

        ## Training Process

        Training involves feeding data through the network and computing a loss.
        Backpropagation calculates gradients, and gradient descent updates weights.
        This iterative process minimises the loss function over many epochs.
    """).strip()

    info("Running agentic chunking on a short document...")
    try:
        from smartchunk import ChunkingPipeline, ChunkingConfig, ChunkingStrategy
        from smartchunk.models import DocumentType

        cfg = ChunkingConfig(
            strategy=ChunkingStrategy.AGENTIC,
            agentic_provider_instance=provider,
            target_chunk_tokens=100,
            max_chunk_tokens=200,
            min_chunk_tokens=20,
            add_heading_context=True,
            agentic_fallback_to_semantic=False,  # force real LLM — no fallback
        )
        pipeline = ChunkingPipeline(cfg)
        chunks = pipeline.chunk_text(sample, "test.md", DocumentType.MARKDOWN)

        ok(f"Produced {len(chunks)} chunks")
        for i, c in enumerate(chunks):
            rationale = c.metadata.agentic_rationale or "(no rationale)"
            provider_label = c.metadata.extra.get("llm_provider", "unknown")
            print(f"\n        {bold(f'Chunk {i+1}:')} [{c.metadata.token_estimate} tok]")
            print(f"          Provider:  {dim(provider_label)}")
            print(f"          Rationale: {dim(rationale[:80])}")
            print(f"          Text:      {c.text[:100].strip()!r}")

        agentic_chunks = [c for c in chunks if "Fallback" not in (c.metadata.agentic_rationale or "")]
        if agentic_chunks:
            ok(f"{len(agentic_chunks)}/{len(chunks)} chunks have LLM rationale")
        else:
            fail("All chunks fell back to token-budget split — JSON parsing may have failed")
            return False

        return True
    except Exception as e:
        fail(f"Chunking failed: {e}")
        return False


def step8_evaluation(provider) -> bool:
    step(8, "Run quality evaluation on Azure-chunked output")
    sample = textwrap.dedent("""\
        # Transformer Architecture

        The transformer architecture was introduced in the paper
        "Attention Is All You Need" (Vaswani et al., 2017). Unlike RNNs,
        transformers process entire sequences in parallel using self-attention.

        ## Self-Attention Mechanism

        Self-attention allows each token to attend to every other token.
        Query, key, and value vectors are computed for each token.
        Attention weights are the scaled dot-product of queries and keys.

        ## Applications

        Transformers underpin modern LLMs including GPT-4, Claude, and Gemini.
        They are also used in vision models, code generation, and protein folding.
    """).strip()

    qa = [
        ("Who wrote the original transformer paper?", "Vaswani et al"),
        ("What year was the transformer introduced?", "2017"),
        ("What is self-attention?", "each token to attend to every other token"),
    ]

    try:
        from smartchunk import ChunkingPipeline, ChunkingConfig, ChunkingStrategy
        from smartchunk.evaluation import evaluate_chunks

        cfg = ChunkingConfig(
            strategy=ChunkingStrategy.AGENTIC,
            agentic_provider_instance=provider,
            target_chunk_tokens=100,
            max_chunk_tokens=200,
            min_chunk_tokens=20,
            add_heading_context=True,
            agentic_fallback_to_semantic=True,   # always on — handles weaker models gracefully
        )
        chunks = ChunkingPipeline(cfg).chunk_text(sample)
        if not chunks:
            fail("No chunks produced — provider may not support JSON output reliably")
            info("gpt-35-turbo has limited JSON reliability; consider gpt-4o or gpt-4-turbo")
            return False
        report = evaluate_chunks(chunks, sample, cfg, qa_pairs=qa)

        score = report.overall_score()
        ok(f"Overall score: {score:.1f} / 100")
        ok(f"Coverage:      {report.coverage.coverage_ratio:.0%}")
        ok(f"Hit@3:         {report.retrieval.hit_at_3:.0%}")
        ok(f"In-range:      {report.size.target_zone_ratio:.0%}")

        if score >= 50:
            ok("Quality is acceptable for production use")
            return True
        else:
            fail(f"Quality score {score:.1f} is below the 50-point threshold")
            return False
    except Exception as e:
        fail(f"Evaluation failed: {e}")
        return False


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Step-by-step Azure OpenAI setup verification for SmartChunk",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--endpoint",   default=os.environ.get("AZURE_OPENAI_ENDPOINT",    ""))
    parser.add_argument("--deployment", default=os.environ.get("AZURE_OPENAI_DEPLOYMENT",  ""))
    parser.add_argument("--key",        default=os.environ.get("AZURE_OPENAI_API_KEY",     ""))
    parser.add_argument("--version",    default=os.environ.get("AZURE_OPENAI_API_VERSION", "2024-02-01"))
    args = parser.parse_args()

    header("SmartChunk — Azure OpenAI Setup Verification")

    steps_passed = []
    steps_failed = []

    # Steps 1–3: no live calls
    steps_passed.append(step1_check_packages()) or steps_failed.append(1)
    steps_passed.append(step2_check_env_vars(args.endpoint, args.deployment, args.key, args.version)) or steps_failed.append(2)
    steps_passed.append(step3_import_smartchunk()) or steps_failed.append(3)

    # Step 4: build provider
    provider = step4_build_provider(args.endpoint, args.deployment, args.key, args.version)
    if provider:
        steps_passed.append(True)
    else:
        steps_failed.append(4)
        header("Cannot continue — provider could not be built (see Step 4)")
        sys.exit(1)

    # Steps 5–8: live API calls
    for fn, n in [(step5_simple_completion, 5), (step6_json_completion, 6),
                  (step7_agentic_chunking, 7), (step8_evaluation, 8)]:
        result = fn(provider)
        steps_passed.append(result)
        if not result:
            steps_failed.append(n)

    # Summary
    header("Summary")
    total = 8
    passed = sum(1 for r in steps_passed if r)
    print(f"\n  {bold('Result:')} {passed}/{total} steps passed\n")
    if steps_failed:
        print(f"  {red('Failed steps:')} {steps_failed}")
        print(f"\n  {yellow('Resolve the failures above, then re-run this script.')}")
        print(f"  Once all steps pass, run the full test suite:")
        print(f"\n    {bold('pytest tests/integration/test_azure_openai.py -v -m requires_azure')}\n")
        sys.exit(1)
    else:
        print(f"  {green('All steps passed!')} Azure OpenAI is correctly configured.")
        print(f"\n  Run the full Azure test suite:")
        print(f"\n    {bold('pytest tests/integration/test_azure_openai.py -v -m requires_azure')}\n")
        sys.exit(0)


if __name__ == "__main__":
    main()
