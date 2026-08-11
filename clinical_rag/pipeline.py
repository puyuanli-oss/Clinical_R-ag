from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Sequence, Tuple

from .core import (
    DEFAULT_RERANKER_MODEL,
    SCHEMA_VERSION,
    RetrievalResult,
    bootstrap_max_distance,
    choose_embedding_model,
)
from .documents import LoadedDocument, build_nodes, load_documents
from .embeddings import EmbeddingBackend, get_embedding_backend, get_reranker
from .generation import (
    GroundingError,
    LocalQwenGenerator,
    generate_and_validate,
    generate_prompt_with_claude,
    generate_prompt_with_gpt,
    generate_with_claude,
    generate_with_gpt,
)
from .retrieval import format_context, format_trace, retrieve
from .storage import (
    get_collection,
    load_manifest,
    replace_collection_transactionally,
    save_manifest,
)
from .thresholds import calibrate_with_encoder, load_calibration_examples
from .ward_round.compiler import compile_prompt
from .ward_round.models import WardRoundRequest
from .ward_round.profiles import profile_rows, resolve_division
from .ward_round.retrieval import collect_division_evidence
from .ward_round.validation import generate_and_validate_ward_round


def _document_manifest(documents: Sequence[LoadedDocument]) -> Dict[str, Dict[str, Any]]:
    return {
        document.doc_id: {
            "source": document.source,
            "file_hash": document.file_hash,
            "file_mtime": document.file_mtime,
            "clinical_metadata": dict(document.clinical_metadata),
        }
        for document in documents
    }


def ingest(args) -> None:
    documents_dir = Path(args.documents)
    if not documents_dir.exists() or not documents_dir.is_dir():
        raise RuntimeError(f"Documents directory was not found: {documents_dir}")
    library_dir = Path(args.library)
    documents = load_documents(
        documents_dir,
        args.ocr,
        args.ocr_language,
        args.ocr_dpi,
        args.ocr_min_chars,
    )
    if not documents:
        raise RuntimeError("No readable TXT, MD or PDF documents were found.")

    language_samples = [page.text for document in documents for page in document.pages]
    model_name = choose_embedding_model(language_samples, args.embedding_model)
    backend = get_embedding_backend(model_name, args.local_models_only)
    configured_threshold = (
        float(args.max_child_distance)
        if args.max_child_distance is not None
        else bootstrap_max_distance(model_name)
    )
    if not 0 <= configured_threshold <= 2:
        raise ValueError("max-child-distance must be between 0 and 2.")

    effective_child = backend.bounded_size(args.chunk_size)
    effective_parent = backend.bounded_size(args.parent_chunk_size)
    effective_router_cap = backend.bounded_size(args.document_router_size)
    manifest: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "collection": args.collection,
        "embedding_model": model_name,
        "embedding_max_content_tokens": backend.max_content_tokens,
        "hierarchy": {
            "token_aware": True,
            "layers": ["document", "parent", "child"],
            "child_tokens_requested": args.chunk_size,
            "child_tokens_effective": effective_child,
            "child_overlap": args.overlap,
            "parent_tokens_requested": args.parent_chunk_size,
            "parent_tokens_effective": effective_parent,
            "parent_overlap": args.parent_overlap,
            "router_tokens_requested": args.document_router_size,
            "router_body_tokens_effective_cap": effective_router_cap,
            "router_prefix_reservation_dynamic": True,
            "router_segments_per_document": 4,
        },
        "ingestion": {
            "ocr_mode": args.ocr,
            "ocr_language": args.ocr_language,
            "ocr_dpi": args.ocr_dpi,
            "ocr_min_chars": args.ocr_min_chars,
        },
        "retrieval": {
            "max_child_distance": configured_threshold,
            "threshold_calibrated": False,
            "threshold_origin": "manual-uncalibrated" if args.max_child_distance is not None else "model-bootstrap",
            "reranker_model": args.reranker_model,
            "always_merge_document_fallback": True,
            "additive_distance_scoring": False,
        },
        "documents": _document_manifest(documents),
    }

    counts = {"document": 0, "parent": 0, "child": 0}

    def batches():
        for document in documents:
            nodes = build_nodes(
                document,
                backend,
                child_tokens=args.chunk_size,
                child_overlap=args.overlap,
                parent_tokens=args.parent_chunk_size,
                parent_overlap=args.parent_overlap,
                router_tokens=args.document_router_size,
            )
            for node in nodes:
                counts[node.node_type] += 1
            embeddings = backend.encode_passages([node.text for node in nodes])
            yield nodes, embeddings

    replace_collection_transactionally(
        library_dir,
        args.collection,
        batches(),
        manifest,
    )
    print(
        f"Indexed {len(documents)} documents as {counts['document']} router, "
        f"{counts['parent']} parent and {counts['child']} child nodes."
    )
    print(
        f"Embedding model: {model_name}; effective token limits: "
        f"child={effective_child}, parent={effective_parent}, router-body-cap={effective_router_cap}."
    )
    print(
        f"Initial maximum child distance: {configured_threshold:.4f} "
        "(conservative bootstrap; use calibrate-threshold before clinical deployment)."
    )


def calibrate_threshold(args) -> None:
    library_dir = Path(args.library)
    manifest = load_manifest(library_dir, args.collection)
    validate_manifest(manifest)
    examples = load_calibration_examples(Path(args.dataset))
    model_name = manifest["embedding_model"]
    backend = get_embedding_backend(model_name, args.local_models_only)
    result = calibrate_with_encoder(
        examples,
        backend.encode_queries,
        backend.encode_passages,
        minimum_precision=args.minimum_precision,
    )
    manifest.setdefault("retrieval", {})["max_child_distance"] = result.max_distance
    manifest["retrieval"]["threshold_calibrated"] = True
    manifest["retrieval"]["threshold_origin"] = "labeled-jsonl"
    manifest["retrieval"]["calibration"] = {
        "dataset": str(Path(args.dataset).resolve()),
        "precision": result.precision,
        "recall": result.recall,
        "f_beta_0_5": result.f_beta,
        "positives": result.positives,
        "negatives": result.negatives,
        "minimum_precision_requested": args.minimum_precision,
        "met_minimum_precision": result.met_minimum_precision,
    }
    save_manifest(library_dir, args.collection, manifest)
    print(
        f"Saved calibrated maximum distance {result.max_distance:.6f}: "
        f"precision={result.precision:.3f}, recall={result.recall:.3f}, "
        f"F0.5={result.f_beta:.3f}."
    )
    if not result.met_minimum_precision:
        print(
            "Warning: no threshold met the requested minimum precision; the best F0.5 threshold was saved. "
            "Add more representative examples before clinical deployment."
        )


def validate_manifest(manifest: Dict[str, Any]) -> None:
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise RuntimeError(
            "This collection does not use the current token-safe schema. Re-run ingest with this project."
        )
    if not manifest.get("embedding_model"):
        raise RuntimeError("Manifest is missing its embedding model.")


def _load_retrieval_components(args):
    library_dir = Path(args.library)
    manifest = load_manifest(library_dir, args.collection)
    validate_manifest(manifest)
    if args.require_calibrated_threshold and not manifest.get("retrieval", {}).get(
        "threshold_calibrated", False
    ):
        raise RuntimeError(
            "This library still uses an uncalibrated bootstrap threshold. Run calibrate-threshold first, "
            "or omit --require-calibrated-threshold for non-clinical testing."
        )
    collection = get_collection(library_dir, args.collection, create=False)
    model_name = manifest["embedding_model"]
    if args.embedding_model != "auto" and args.embedding_model != model_name:
        raise RuntimeError(
            f"The index uses '{model_name}', but the query requested '{args.embedding_model}'."
        )
    backend = get_embedding_backend(model_name, args.local_models_only)
    requested_reranker = args.reranker_model
    if requested_reranker == "auto":
        requested_reranker = manifest.get("retrieval", {}).get(
            "reranker_model", DEFAULT_RERANKER_MODEL
        )
    reranker = None if requested_reranker == "none" else get_reranker(
        requested_reranker,
        local_files_only=args.local_models_only,
        device=args.reranker_device,
    )
    return library_dir, manifest, collection, backend, reranker


def ask(args) -> None:
    _, manifest, collection, backend, reranker = _load_retrieval_components(args)
    results, trace = retrieve(
        args.question,
        collection,
        manifest,
        backend,
        reranker,
        top_k=args.top_k,
        document_top_k=args.document_top_k,
        parent_top_k=args.parent_top_k,
        parent_child_k=args.parent_child_k,
        fallback_child_k=args.fallback_child_k,
        max_child_distance=args.max_child_distance,
        context_mode=args.context_mode,
    )
    if args.show_hierarchy:
        print("\n--- Hierarchical retrieval trace ---\n")
        print(format_trace(trace))
    print("\n--- Retrieved evidence ---\n")
    print(format_context(results) if results else "No evidence passed the relevance threshold.")
    if args.retrieve_only:
        return
    print("\n--- Generated answer ---\n")
    if not results:
        if any("\u4e00" <= char <= "\u9fff" for char in args.question):
            print("未检索到达到相关性阈值的证据，因此无法可靠回答该问题。")
        else:
            print("No evidence passed the relevance threshold, so the question cannot be answered reliably.")
        return

    if args.generator == "gpt":
        answer = generate_and_validate(
            lambda repair_error: generate_with_gpt(
                args.question,
                results,
                args.model,
                args.allow_external_generation,
                repair_error,
            ),
            attempts=args.grounding_attempts,
        )
    elif args.generator == "claude":
        if not args.claude_model:
            raise RuntimeError("--claude-model or ANTHROPIC_MODEL is required.")
        answer = generate_and_validate(
            lambda repair_error: generate_with_claude(
                question=args.question,
                results=results,
                model=args.claude_model,
                max_tokens=args.claude_max_tokens,
                allow_external_generation=args.allow_external_generation,
                repair_error=repair_error,
            ),
            attempts=args.grounding_attempts,
        )
    else:
        qwen = LocalQwenGenerator(Path(args.qwen_model_path), args.qwen_device)
        answer = generate_and_validate(
            lambda repair_error: qwen.generate(
                args.question,
                results,
                max_new_tokens=args.qwen_max_new_tokens,
                requested_input_limit=args.qwen_max_input_tokens,
                repair_error=repair_error,
            ),
            attempts=args.grounding_attempts,
        )
    print(answer)


def _ward_round_request(args) -> WardRoundRequest:
    return WardRoundRequest(
        patient_id=args.patient_id,
        encounter_id=args.encounter_id,
        division_code=args.division_code,
        as_of=args.as_of,
        report_type=args.report_type,
        local_ward_name=args.local_ward_name,
        language=args.language,
    )


def ward_round(args) -> None:
    request = _ward_round_request(args)
    request.validate()
    profile = resolve_division(request.division_code)
    _, manifest, collection, backend, reranker = _load_retrieval_components(args)
    metadata_filters = {
        "patient_id": request.patient_id,
        "encounter_id": request.encounter_id,
        "document_status": "active",
    }

    def retrieve_one(question: str, top_k: int, context_mode: str):
        return retrieve(
            question,
            collection,
            manifest,
            backend,
            reranker,
            top_k=top_k,
            document_top_k=args.document_top_k,
            parent_top_k=args.parent_top_k,
            parent_child_k=args.parent_child_k,
            fallback_child_k=args.fallback_child_k,
            max_child_distance=args.max_child_distance,
            context_mode=context_mode,
            metadata_filters=metadata_filters,
        )

    results, retrieval_trace = collect_division_evidence(
        profile,
        retrieve_one,
        candidates_per_facet=args.facet_top_k,
        final_per_facet=args.sources_per_facet,
        max_total_sources=args.max_total_sources,
        as_of=request.as_of,
    )
    bundle = compile_prompt(request, results, profile)
    if args.emit_prompt_trace:
        print("\n--- Ward-round prompt trace ---\n")
        print(
            json.dumps(
                {"retrieval": retrieval_trace, "prompt": bundle.trace},
                indent=2,
                ensure_ascii=False,
                sort_keys=True,
            )
        )
    print("\n--- Retrieved ward-round evidence ---\n")
    print(format_context(results) if results else "No patient-scoped evidence passed retrieval.")
    if args.retrieve_only:
        return
    print("\n--- Generated division report ---\n")
    if not results:
        print(
            "No evidence matched the requested patient, encounter, division facets, and relevance "
            "threshold. The report was not generated."
        )
        return

    if args.generator == "gpt":
        answer = generate_and_validate_ward_round(
            lambda repair_error: generate_prompt_with_gpt(
                bundle.system_prompt,
                bundle.user_prompt,
                results,
                args.model,
                args.allow_external_generation,
                repair_error,
            ),
            request,
            profile,
            attempts=args.grounding_attempts,
        )
    elif args.generator == "claude":
        if not args.claude_model:
            raise RuntimeError("--claude-model or ANTHROPIC_MODEL is required.")
        answer = generate_and_validate_ward_round(
            lambda repair_error: generate_prompt_with_claude(
                system_prompt=bundle.system_prompt,
                user_prompt=bundle.user_prompt,
                results=results,
                model=args.claude_model,
                max_tokens=args.claude_max_tokens,
                allow_external_generation=args.allow_external_generation,
                repair_error=repair_error,
            ),
            request,
            profile,
            attempts=args.grounding_attempts,
        )
    else:
        qwen = LocalQwenGenerator(Path(args.qwen_model_path), args.qwen_device)
        answer = generate_and_validate_ward_round(
            lambda repair_error: qwen.generate_prompt(
                bundle.system_prompt,
                bundle.user_prompt,
                results,
                max_new_tokens=args.qwen_max_new_tokens,
                requested_input_limit=args.qwen_max_input_tokens,
                repair_error=repair_error,
            ),
            request,
            profile,
            attempts=args.grounding_attempts,
        )
    print(answer)


def prompt_debug(args) -> None:
    request = _ward_round_request(args)
    profile = resolve_division(request.division_code)
    results: list[RetrievalResult] = []
    if args.evidence_json:
        path = Path(args.evidence_json)
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            raise RuntimeError(f"Invalid evidence JSON: {path}") from error
        if not isinstance(payload, list):
            raise RuntimeError("Evidence JSON must contain an array of evidence objects.")
        for index, item in enumerate(payload, start=1):
            if not isinstance(item, dict) or not isinstance(item.get("text"), str):
                raise RuntimeError(f"Evidence item {index} must contain text.")
            metadata = item.get("metadata", {})
            if not isinstance(metadata, dict):
                raise RuntimeError(f"Evidence item {index} metadata must be an object.")
            results.append(
                RetrievalResult(
                    text=item["text"],
                    metadata=dict(metadata),
                    child_distance=float(item.get("child_distance", 0.0)),
                    reranker_score=(
                        None
                        if item.get("reranker_score") is None
                        else float(item["reranker_score"])
                    ),
                )
            )
    bundle = compile_prompt(request, results, profile)
    print("--- Prompt trace ---")
    print(json.dumps(bundle.trace, indent=2, ensure_ascii=False, sort_keys=True))
    print("\n--- System prompt ---\n")
    print(bundle.system_prompt)
    print("\n--- User prompt ---\n")
    print(bundle.user_prompt)


def list_divisions(args) -> None:
    for code, name, report_mode in profile_rows():
        print(f"{code} | {name} | {report_mode}")


def list_documents(args) -> None:
    manifest = load_manifest(Path(args.library), args.collection)
    validate_manifest(manifest)
    documents = manifest.get("documents", {})
    if not documents:
        print("No indexed documents.")
        return
    for doc_id, item in sorted(documents.items(), key=lambda pair: pair[1].get("source", "")):
        print(
            f"{item.get('source', 'unknown')} | doc_id={doc_id} | "
            f"hash={item.get('file_hash', '')} | mtime={item.get('file_mtime', '')}"
        )


def show_settings(args) -> None:
    manifest = load_manifest(Path(args.library), args.collection)
    validate_manifest(manifest)
    print(json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True))
