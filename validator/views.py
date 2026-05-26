import json
import re
from pathlib import Path

from django.conf import settings
from django.contrib import messages
from django.db.models import Count, Q
from django.http import Http404, JsonResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.urls import reverse
from django.views.decorators.http import require_http_methods

from .models import ExtractedSection, FinalLabel, OmrImage
from .services.ocr_manager import OcrManager
from .utils import validate_section_text


QWEN3VL_JSON_PATH = Path(settings.BASE_DIR) / "output" / "infer_qwen3vl.json"
QWEN3VL_MODEL_ID = "Qwen/Qwen3-VL-2B-Instruct"
_QWEN3VL_CACHE: dict | None = None


def _load_qwen3vl_results() -> list[dict]:
    """Load output/infer_qwen3vl.json once and cache the parsed list."""
    global _QWEN3VL_CACHE
    if _QWEN3VL_CACHE is None or _QWEN3VL_CACHE.get("mtime") != QWEN3VL_JSON_PATH.stat().st_mtime:
        if not QWEN3VL_JSON_PATH.exists():
            return []
        data = json.loads(QWEN3VL_JSON_PATH.read_text())
        _QWEN3VL_CACHE = {"data": data, "mtime": QWEN3VL_JSON_PATH.stat().st_mtime}
    return _QWEN3VL_CACHE["data"]


def _clean_qwen_answer(answer: str, section: str) -> str:
    """Strip Qwen3-VL's reasoning preamble and return just the predicted code.

    The base model often emits chain-of-thought before the answer. Strategy:
      - take everything after the last </think> tag if present
      - otherwise the last non-empty line
      - then keep only alphanumeric chunks and pick the longest one with at
        least one digit (or the longest one if none have digits)
    """
    if not answer:
        return ""
    txt = answer
    if "</think>" in txt:
        txt = txt.split("</think>")[-1]
    lines = [ln.strip() for ln in txt.strip().splitlines() if ln.strip()]
    tail = lines[-1] if lines else ""
    chunks = re.findall(r"[A-Za-z0-9]+", tail)
    if not chunks:
        chunks = re.findall(r"[A-Za-z0-9]+", txt)
    if not chunks:
        return ""
    with_digits = [c for c in chunks if any(ch.isdigit() for ch in c)]
    pool = with_digits or chunks
    return max(pool, key=len)


def _media_url(path: str) -> str:
    return settings.MEDIA_URL + path.lstrip("/")


def _worker_params(request) -> tuple[int, int]:
    """Read ?worker=N&workers=M from the query string. Returns (0, 1) when
    invalid or unset, meaning "no slice — show everything".
    """
    try:
        worker = int(request.GET.get("worker", 0))
        workers = int(request.GET.get("workers", 1))
    except (TypeError, ValueError):
        return 0, 1
    if worker < 1 or workers < 1 or worker > workers:
        return 0, 1
    return worker, workers


def _worker_id_set(worker: int, workers: int) -> set[int] | None:
    """Return the set of section IDs assigned to (worker, workers), or None
    when there's no slicing (single-worker mode).

    Sections are split into ``workers`` contiguous chunks of equal size.
    Worker 1 gets the earliest chunk, worker M the last.
    """
    if worker < 1 or workers <= 1:
        return None
    all_ids = list(
        ExtractedSection.objects.order_by("id").values_list("id", flat=True)
    )
    if not all_ids:
        return set()
    chunk_size = (len(all_ids) + workers - 1) // workers
    start = (worker - 1) * chunk_size
    end = start + chunk_size
    return set(all_ids[start:end])


def _next_pending_section(
    after_id: int | None = None,
    worker: int = 0,
    workers: int = 1,
) -> ExtractedSection | None:
    qs = ExtractedSection.objects.filter(final_label__isnull=True).order_by("id")
    if after_id is not None:
        qs = qs.filter(id__gt=after_id)
    ids = _worker_id_set(worker, workers)
    if ids is not None:
        qs = qs.filter(id__in=ids)
    return qs.first()


def _worker_query(worker: int, workers: int, status: str | None = None) -> str:
    """Build the ``?worker=…&workers=…`` query string to preserve the
    reviewer's slice across page transitions."""
    parts = []
    if worker and workers > 1:
        parts.append(f"worker={worker}")
        parts.append(f"workers={workers}")
    if status and status != "all":
        parts.append(f"status={status}")
    return ("?" + "&".join(parts)) if parts else ""


def dashboard(request):
    status_filter = request.GET.get("status", "all")
    worker, workers = _worker_params(request)

    sections = (
        ExtractedSection.objects.select_related("omr_image")
        .prefetch_related("predictions", "final_label")
        .order_by("omr_image_id", "section_type")
    )

    if status_filter == "pending":
        sections = sections.filter(final_label__isnull=True)
    elif status_filter == "completed":
        sections = sections.filter(
            final_label__isnull=False
        ).exclude(final_label__selected_model=FinalLabel.MODEL_AUTO_CONSENSUS)
    elif status_filter == "auto_validated":
        sections = sections.filter(
            final_label__selected_model=FinalLabel.MODEL_AUTO_CONSENSUS
        )

    # Worker slicing: only show this worker's chunk.
    worker_ids = _worker_id_set(worker, workers)
    if worker_ids is not None:
        sections = sections.filter(id__in=worker_ids)

    sections = sections[:500]

    rows = []
    for s in sections:
        rows.append(
            {
                "id": s.id,
                "image_name": s.omr_image.image_name,
                "section_type": s.section_type,
                "status": s.queue_status,
                "n_predictions": s.predictions.count(),
                "final_text": getattr(getattr(s, "final_label", None), "final_text", ""),
            }
        )

    base_qs = ExtractedSection.objects.all()
    if worker_ids is not None:
        base_qs = base_qs.filter(id__in=worker_ids)

    totals = base_qs.aggregate(
        total=Count("id"),
        completed=Count("id", filter=Q(final_label__isnull=False)),
        pending=Count("id", filter=Q(final_label__isnull=True)),
    )

    return render(
        request,
        "validator/dashboard.html",
        {
            "rows": rows,
            "status_filter": status_filter,
            "totals": totals,
            "worker": worker,
            "workers": workers,
            "worker_query": _worker_query(worker, workers),
        },
    )


@require_http_methods(["GET", "POST"])
def review(request, section_id: int):
    section = get_object_or_404(
        ExtractedSection.objects.select_related("omr_image"), pk=section_id
    )
    predictions = list(section.predictions.order_by("model_name"))

    # Workers come from either ?worker=&workers= on GET or from hidden
    # form fields on POST (so saving doesn't drop the reviewer's slice).
    worker, workers = _worker_params(request)
    if request.method == "POST":
        try:
            worker = int(request.POST.get("worker", worker))
            workers = int(request.POST.get("workers", workers))
        except (TypeError, ValueError):
            pass
        if worker < 1 or workers < 1 or worker > workers:
            worker, workers = 0, 1

    worker_q = _worker_query(worker, workers)

    if request.method == "POST":
        final_text = (request.POST.get("final_text") or "").strip()
        selected_model = request.POST.get("selected_model") or FinalLabel.MODEL_MANUAL
        notes = request.POST.get("reviewer_notes", "").strip()

        # Allow notes-only saves so the reviewer can flag unreadable sections
        # without committing to a final value. Reject only when BOTH the
        # value and notes are empty.
        if not final_text and not notes:
            messages.error(request, "Either enter a final value or add a note before saving.")
            return redirect(reverse("review", args=[section.id]) + worker_q)

        # Only enforce the regex when a final value was actually entered.
        if final_text:
            ok, err = validate_section_text(section.section_type, final_text)
            if not ok:
                messages.error(request, err)
                return redirect(reverse("review", args=[section.id]) + worker_q)

        FinalLabel.objects.update_or_create(
            section=section,
            defaults={
                "final_text": final_text,
                "selected_model": selected_model,
                "reviewer_notes": notes,
            },
        )
        section.omr_image.recompute_status()
        messages.success(
            request,
            f"Saved: {final_text}" if final_text else "Saved (notes only)",
        )

        nxt = (
            _next_pending_section(after_id=section.id, worker=worker, workers=workers)
            or _next_pending_section(worker=worker, workers=workers)
        )
        if nxt is not None:
            return redirect(reverse("review", args=[nxt.id]) + worker_q)
        return redirect(reverse("dashboard") + worker_q)

    final_label = getattr(section, "final_label", None)

    # Next-pending target (skip button + Save & next). Stays within slice.
    nxt = (
        _next_pending_section(after_id=section.id, worker=worker, workers=workers)
        or _next_pending_section(worker=worker, workers=workers)
    )
    next_url = (
        reverse("review", args=[nxt.id]) + worker_q
        if nxt
        else reverse("dashboard") + worker_q
    )

    return render(
        request,
        "validator/review.html",
        {
            "section": section,
            "predictions": predictions,
            "final_label": final_label,
            "original_url": _media_url(section.omr_image.original_image_path),
            "section_url": _media_url(section.image_path),
            "model_names": OcrManager.registered_names(),
            "next_url": next_url,
            "worker": worker,
            "workers": workers,
            "worker_query": worker_q,
            "dashboard_url": reverse("dashboard") + worker_q,
        },
    )


def stats(request):
    section_totals = ExtractedSection.objects.aggregate(
        total=Count("id"),
        completed=Count("id", filter=Q(final_label__isnull=False)),
        pending=Count("id", filter=Q(final_label__isnull=True)),
        auto_validated=Count(
            "id",
            filter=Q(final_label__selected_model=FinalLabel.MODEL_AUTO_CONSENSUS),
        ),
    )
    by_section_type = (
        ExtractedSection.objects.values("section_type")
        .annotate(
            total=Count("id"),
            completed=Count("id", filter=Q(final_label__isnull=False)),
        )
        .order_by("section_type")
    )
    image_totals = OmrImage.objects.aggregate(
        total=Count("id"),
        completed=Count("id", filter=Q(status=OmrImage.STATUS_COMPLETED)),
    )
    by_model = (
        FinalLabel.objects.values("selected_model")
        .annotate(n=Count("id"))
        .order_by("-n")
    )
    return render(
        request,
        "validator/stats.html",
        {
            "section_totals": section_totals,
            "image_totals": image_totals,
            "by_section_type": list(by_section_type),
            "by_model": list(by_model),
        },
    )


def export_json(request):
    """Export every section as JSON, grouped by OMR image.

    Each section row includes:
      - image: the original OMR image path
      - section_image: the extracted crop path
      - predictions: list of {model, text, confidence} from every OCR model
      - final_text / selected_model / reviewed_at: present if a human label exists

    Query params:
      ?only=labeled   limit to sections that have a FinalLabel
    """
    only_labeled = request.GET.get("only") == "labeled"

    sections = (
        ExtractedSection.objects.select_related("omr_image")
        .prefetch_related("predictions", "final_label")
        .order_by("omr_image__image_name", "section_type")
    )
    if only_labeled:
        sections = sections.filter(final_label__isnull=False)

    grouped: dict[str, dict] = {}
    for section in sections:
        image_name = section.omr_image.image_name
        entry = grouped.setdefault(
            image_name,
            {
                "image_name": image_name,
                "image": section.omr_image.original_image_path,
                "sections": {},
            },
        )

        section_data = {
            "section_image": section.image_path,
            "predictions": [
                {
                    "model": p.model_name,
                    "text": p.predicted_text,
                    "confidence": round(p.confidence, 3),
                }
                for p in section.predictions.all()
            ],
            "status": section.queue_status,
        }
        final = getattr(section, "final_label", None)
        if final is not None:
            section_data["final_text"] = final.final_text
            section_data["selected_model"] = final.selected_model
            section_data["reviewer_notes"] = final.reviewer_notes
            section_data["reviewed_at"] = final.reviewed_at.isoformat()

        entry["sections"][section.section_type] = section_data

    payload = {"count": len(grouped), "results": list(grouped.values())}
    response = JsonResponse(payload, json_dumps_params={"indent": 2, "ensure_ascii": False})
    fname = "validated_labels.json" if only_labeled else "ocr_predictions.json"
    response["Content-Disposition"] = f'attachment; filename="{fname}"'
    return response


# ----------------------------------------------------------------------
# Qwen3-VL zero-shot dashboard (reads output/infer_qwen3vl.json directly,
# no DB — separate from the main OcrPrediction-backed dashboard).
# ----------------------------------------------------------------------
def qwen3vl_dashboard(request):
    data = _load_qwen3vl_results()

    folder_filter = request.GET.get("folder", "").strip()
    q = request.GET.get("q", "").strip().lower()

    try:
        page = max(1, int(request.GET.get("page", 1)))
    except (TypeError, ValueError):
        page = 1
    try:
        page_size = max(20, min(500, int(request.GET.get("page_size", 100))))
    except (TypeError, ValueError):
        page_size = 100

    folders = sorted({r["folder"] for r in data})

    filtered = data
    if folder_filter:
        filtered = [r for r in filtered if r["folder"] == folder_filter]
    if q:
        def hit(r):
            blob = " ".join(
                str(r["fields"].get(k, {}).get("answer", ""))
                for k in ("registration_no", "roll_no", "course_code")
            ).lower()
            return q in blob or q in r["sheet"].lower() or q in r["folder"].lower()
        filtered = [r for r in filtered if hit(r)]

    total = len(filtered)
    num_pages = max(1, (total + page_size - 1) // page_size)
    page = min(page, num_pages)
    start = (page - 1) * page_size
    end = start + page_size

    rows = []
    for r in filtered[start:end]:
        f = r["fields"]
        rows.append({
            "folder": r["folder"],
            "sheet": r["sheet"],
            "reg_raw": f.get("registration_no", {}).get("answer", ""),
            "roll_raw": f.get("roll_no", {}).get("answer", ""),
            "course_raw": f.get("course_code", {}).get("answer", ""),
            "reg": _clean_qwen_answer(f.get("registration_no", {}).get("answer", ""), "registration_no"),
            "roll": _clean_qwen_answer(f.get("roll_no", {}).get("answer", ""), "roll_no"),
            "course": _clean_qwen_answer(f.get("course_code", {}).get("answer", ""), "course_code"),
            "seconds": round(
                sum(f.get(k, {}).get("seconds", 0) for k in ("registration_no", "roll_no", "course_code")),
                2,
            ),
        })

    pages = [{"n": i + 1, "active": (i + 1) == page} for i in range(num_pages)]

    return render(
        request,
        "validator/qwen3vl_dashboard.html",
        {
            "rows": rows,
            "total": total,
            "total_all": len(data),
            "page": page,
            "pages": pages,
            "num_pages": num_pages,
            "page_size": page_size,
            "start_index": start + 1,
            "end_index": min(end, total),
            "folders": folders,
            "folder_filter": folder_filter,
            "q": q,
            "model_id": QWEN3VL_MODEL_ID,
            "json_path": str(QWEN3VL_JSON_PATH.relative_to(settings.BASE_DIR)),
        },
    )


def qwen3vl_detail(request, folder: str, sheet: str):
    data = _load_qwen3vl_results()
    record = next(
        (r for r in data if r["folder"] == folder and r["sheet"] == sheet),
        None,
    )
    if record is None:
        raise Http404(f"No qwen3vl result for {folder}/{sheet}")

    # Section crops live at MEDIA_ROOT / sections/part-d/<folder>/<sheet>/<section>.jpg
    base_rel = f"sections/part-d/{folder}/{sheet}"
    sections = []
    for sec_key, label in [
        ("registration_no", "Registration No"),
        ("roll_no", "Roll No"),
        ("course_code", "Course Code"),
    ]:
        rec = record["fields"].get(sec_key, {})
        answer = rec.get("answer", "")
        sections.append({
            "key": sec_key,
            "label": label,
            "raw": answer,
            "cleaned": _clean_qwen_answer(answer, sec_key),
            "seconds": rec.get("seconds", 0),
            "image_url": settings.MEDIA_URL + f"{base_rel}/{sec_key}.jpg",
        })

    # Index for prev / next navigation within the JSON order.
    idx = next(
        (i for i, r in enumerate(data) if r["folder"] == folder and r["sheet"] == sheet),
        None,
    )
    prev_url = None
    next_url = None
    if idx is not None:
        if idx > 0:
            prev_url = reverse("qwen3vl_detail", args=[data[idx - 1]["folder"], data[idx - 1]["sheet"]])
        if idx < len(data) - 1:
            next_url = reverse("qwen3vl_detail", args=[data[idx + 1]["folder"], data[idx + 1]["sheet"]])

    return render(
        request,
        "validator/qwen3vl_detail.html",
        {
            "folder": folder,
            "sheet": sheet,
            "sections": sections,
            "model_id": QWEN3VL_MODEL_ID,
            "prev_url": prev_url,
            "next_url": next_url,
            "position": (idx + 1) if idx is not None else 0,
            "total": len(data),
        },
    )


# ----------------------------------------------------------------------
# Fine-tuned (qwen3vl-omr-lora-v2.2) dashboard. Reads output/infer_qwen3vl_v22.json
# written by run_finetune_pipeline.py.
# ----------------------------------------------------------------------
FINETUNE_JSON_PATH = Path(settings.BASE_DIR) / "output" / "infer_qwen2vl_eval200.json"
FINETUNE_MODEL_ID = "Qwen2-VL-2B-Instruct + LoRA (eval split, 187/200=93.5%)"
_FINETUNE_CACHE: dict | None = None


def _load_finetune_results() -> dict:
    global _FINETUNE_CACHE
    if not FINETUNE_JSON_PATH.exists():
        return {"results": [], "completed": 0, "total": 0, "model": FINETUNE_MODEL_ID}
    mtime = FINETUNE_JSON_PATH.stat().st_mtime
    if _FINETUNE_CACHE is None or _FINETUNE_CACHE.get("mtime") != mtime:
        payload = json.loads(FINETUNE_JSON_PATH.read_text())
        if isinstance(payload, list):
            payload = {"results": payload, "completed": len(payload), "total": len(payload), "model": FINETUNE_MODEL_ID}
        _FINETUNE_CACHE = {"data": payload, "mtime": mtime}
    return _FINETUNE_CACHE["data"]


def finetune_dashboard(request):
    payload = _load_finetune_results()
    data = payload.get("results", [])

    folder_filter = request.GET.get("folder", "").strip()
    status_filter = request.GET.get("status", "all").strip()
    q = request.GET.get("q", "").strip().lower()

    try:
        page = max(1, int(request.GET.get("page", 1)))
    except (TypeError, ValueError):
        page = 1
    try:
        page_size = max(20, min(500, int(request.GET.get("page_size", 100))))
    except (TypeError, ValueError):
        page_size = 100

    folders = sorted({r["folder"] for r in data})

    filtered = data
    if folder_filter:
        filtered = [r for r in filtered if r["folder"] == folder_filter]
    if status_filter in ("success", "error"):
        def has_status(r):
            return any(f.get("status") == status_filter for f in r["fields"].values())
        filtered = [r for r in filtered if has_status(r)]
    if q:
        def hit(r):
            blob = " ".join(str(r["fields"].get(k, {}).get("answer", "")) for k in ("registration_no", "roll_no", "course_code")).lower()
            return q in blob or q in r["sheet"].lower() or q in r["folder"].lower()
        filtered = [r for r in filtered if hit(r)]

    total = len(filtered)
    num_pages = max(1, (total + page_size - 1) // page_size)
    page = min(page, num_pages)
    start = (page - 1) * page_size
    end = start + page_size

    labels = _load_finetune_labels()
    rows = []
    for r in filtered[start:end]:
        f = r["fields"]
        key = f"{r['folder']}/{r['sheet']}"
        rows.append({
            "folder": r["folder"],
            "sheet": r["sheet"],
            "reg": f.get("registration_no", {}),
            "roll": f.get("roll_no", {}),
            "course": f.get("course_code", {}),
            "final_reg":    labels.get(f"{key}/registration_no", {}).get("final_text", ""),
            "final_roll":   labels.get(f"{key}/roll_no", {}).get("final_text", ""),
            "final_course": labels.get(f"{key}/course_code", {}).get("final_text", ""),
        })

    pages = [{"n": i + 1, "active": (i + 1) == page} for i in range(num_pages)]

    field_counts = {"registration_no": {"success": 0, "error": 0},
                    "roll_no": {"success": 0, "error": 0},
                    "course_code": {"success": 0, "error": 0}}
    overall = {"success": 0, "error": 0}
    for r in data:
        for sec, rec in r["fields"].items():
            st = rec.get("status", "error")
            if sec in field_counts:
                field_counts[sec][st] = field_counts[sec].get(st, 0) + 1
            overall[st] = overall.get(st, 0) + 1
    overall_total = overall.get("success", 0) + overall.get("error", 0)
    accuracy = (overall.get("success", 0) / overall_total * 100.0) if overall_total else 0.0

    return render(request, "validator/finetune_dashboard.html", {
        "rows": rows,
        "total": total,
        "total_all": len(data),
        "completed": payload.get("completed", len(data)),
        "expected": payload.get("total", len(data)),
        "page": page,
        "pages": pages,
        "num_pages": num_pages,
        "page_size": page_size,
        "start_index": start + 1,
        "end_index": min(end, total),
        "folders": folders,
        "folder_filter": folder_filter,
        "status_filter": status_filter,
        "q": q,
        "model_id": payload.get("model", FINETUNE_MODEL_ID),
        "field_counts": field_counts,
        "overall": overall,
        "accuracy": round(accuracy, 2),
        "labeled_count": len(labels),
    })


def finetune_detail(request, folder: str, sheet: str):
    payload = _load_finetune_results()
    data = payload.get("results", [])
    record = next((r for r in data if r["folder"] == folder and r["sheet"] == sheet), None)
    if record is None:
        raise Http404(f"No fine-tune result for {folder}/{sheet}")

    base_rel = f"sections/{folder}/{sheet}"
    labels = _load_finetune_labels()
    sections = []
    for sec_key, label in [
        ("registration_no", "Registration No"),
        ("roll_no", "Roll No"),
        ("course_code", "Course Code"),
    ]:
        rec = record["fields"].get(sec_key, {})
        saved = labels.get(f"{folder}/{sheet}/{sec_key}", {})
        sections.append({
            "key": sec_key,
            "label": label,
            "raw": rec.get("raw", ""),
            "cleaned": rec.get("cleaned", rec.get("answer", "")),
            "predicted": rec.get("cleaned", rec.get("answer", "")),
            "status": rec.get("status", "error"),
            "message": rec.get("message", ""),
            "ink_ratio": rec.get("ink_ratio", 0.0),
            "seconds": rec.get("seconds", 0),
            "image_url": settings.MEDIA_URL + f"{base_rel}/{sec_key}.jpg",
            "final_text": saved.get("final_text", ""),
            "reviewer_notes": saved.get("reviewer_notes", ""),
            "saved_at": saved.get("saved_at", ""),
        })

    idx = next((i for i, r in enumerate(data) if r["folder"] == folder and r["sheet"] == sheet), None)
    prev_url = next_url = None
    if idx is not None:
        if idx > 0:
            prev_url = reverse("finetune_detail", args=[data[idx - 1]["folder"], data[idx - 1]["sheet"]])
        if idx < len(data) - 1:
            next_url = reverse("finetune_detail", args=[data[idx + 1]["folder"], data[idx + 1]["sheet"]])

    return render(request, "validator/finetune_detail.html", {
        "folder": folder,
        "sheet": sheet,
        "sections": sections,
        "model_id": payload.get("model", FINETUNE_MODEL_ID),
        "prev_url": prev_url,
        "next_url": next_url,
        "position": (idx + 1) if idx is not None else 0,
        "total": len(data),
    })


# ----------------------------------------------------------------------
# Final-value labels for fine-tuned predictions. Stored in a flat JSON file
# so we don't touch the read-only inference output. Keyed "folder/sheet/section".
# ----------------------------------------------------------------------
import datetime  # noqa: E402

def _load_finetune_labels(folder: str | None = None) -> dict:
    """Return all reviewer labels keyed by '<folder>/<sheet>/<section>'.

    Reads from validator.FinetuneLabel (SQLite). The dict shape matches the
    legacy output/finetune_labels.json so existing template/view code keeps
    working unchanged.

    Pass ``folder`` to scope the query (cheap when a reviewer is filtered
    to one batch); omit it for the count/global view.
    """
    from validator.models import FinetuneLabel
    qs = FinetuneLabel.objects.all()
    if folder:
        qs = qs.filter(folder=folder)
    out: dict[str, dict] = {}
    for row in qs:
        out[f"{row.folder}/{row.sheet}/{row.section}"] = {
            "folder": row.folder,
            "sheet": row.sheet,
            "section": row.section,
            "predicted": row.predicted,
            "final_text": row.final_text,
            "reviewer_notes": row.reviewer_notes,
            "matches_prediction": row.matches_prediction,
            "saved_at": row.saved_at.isoformat() if row.saved_at else "",
        }
    return out


@require_http_methods(["POST"])
def finetune_save(request, folder: str, sheet: str):
    """Persist final_value + reviewer_notes for each of the 3 sections on this sheet.

    Uses validator.FinetuneLabel (SQLite, row-level locking) so concurrent
    reviewers no longer clobber each other. Each section is an
    update_or_create on (folder, sheet, section); empty submissions delete
    the row.
    """
    from django.db import transaction
    from validator.models import FinetuneLabel

    payload = _load_finetune_results()
    record = next(
        (r for r in payload.get("results", []) if r["folder"] == folder and r["sheet"] == sheet),
        None,
    )
    if record is None:
        raise Http404(f"No fine-tune result for {folder}/{sheet}")

    saved: list[str] = []
    with transaction.atomic():
        for sec_key in ("registration_no", "roll_no", "course_code"):
            final_text = (request.POST.get(f"final_{sec_key}") or "").strip()
            notes      = (request.POST.get(f"notes_{sec_key}") or "").strip()
            if not final_text and not notes:
                FinetuneLabel.objects.filter(folder=folder, sheet=sheet, section=sec_key).delete()
                continue
            predicted = record["fields"].get(sec_key, {}).get("answer", "")
            FinetuneLabel.objects.update_or_create(
                folder=folder, sheet=sheet, section=sec_key,
                defaults={
                    "predicted": predicted,
                    "final_text": final_text,
                    "reviewer_notes": notes,
                    "matches_prediction": (final_text == predicted),
                },
            )
            saved.append(sec_key)
    if saved:
        messages.success(request, f"Saved final values for: {', '.join(saved)}")
    else:
        messages.success(request, "Cleared all final values")
    # Jump to next sheet if any.
    data = payload.get("results", [])
    idx = next((i for i, r in enumerate(data) if r["folder"] == folder and r["sheet"] == sheet), None)
    if idx is not None and idx < len(data) - 1:
        nxt = data[idx + 1]
        return redirect(reverse("finetune_detail", args=[nxt["folder"], nxt["sheet"]]))
    return redirect(reverse("finetune_dashboard"))
