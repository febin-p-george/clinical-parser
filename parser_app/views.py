import os
import uuid
import asyncio
import tempfile
import shutil

from django.shortcuts import render
from django.http import HttpResponse, JsonResponse
from django.views.decorators.http import require_http_methods
from django.views.decorators.csrf import csrf_exempt

from .agent import process_pdf_batch

# In-memory store: session_id -> csv_bytes
# For multi-worker deployments, replace with Redis or a shared cache.
_results_store: dict[str, bytes] = {}


def index(request):
    return render(request, "parser_app/index.html")


@csrf_exempt
@require_http_methods(["POST"])
def upload(request):
    """
    Accepts one or more PDF files, runs the agent on each concurrently,
    stores the resulting CSV in memory, and returns a session_id.
    """
    files = request.FILES.getlist("pdfs")
    if not files:
        return JsonResponse({"error": "No PDF files were uploaded."}, status=400)

    # Write uploads to a unique temp directory so concurrent users don't clash
    session_id = uuid.uuid4().hex
    tmp_dir = os.path.join(tempfile.gettempdir(), f"clinical_{session_id}")
    os.makedirs(tmp_dir, exist_ok=True)

    pdf_paths = []
    try:
        for f in files:
            if not f.name.lower().endswith(".pdf"):
                continue
            dest = os.path.join(tmp_dir, f.name)
            with open(dest, "wb") as out:
                for chunk in f.chunks():
                    out.write(chunk)
            pdf_paths.append(dest)

        if not pdf_paths:
            return JsonResponse({"error": "No valid PDF files found in upload."}, status=400)

        # Set the API key from environment for this request
        os.environ.setdefault("GOOGLE_GENAI_USE_VERTEXAI", "FALSE")
        api_key = os.environ.get("GOOGLE_API_KEY", "")
        if not api_key:
            return JsonResponse({"error": "GOOGLE_API_KEY is not configured on the server."}, status=500)

        # Run the async agent in a fresh event loop (Django views are sync)
        loop = asyncio.new_event_loop()
        try:
            combined_df = loop.run_until_complete(process_pdf_batch(pdf_paths))
        finally:
            loop.close()

        csv_bytes = combined_df.to_csv(index=False).encode("utf-8")
        _results_store[session_id] = csv_bytes

        total_issues = len(combined_df)
        file_count = len(pdf_paths)

        return JsonResponse({
            "session_id": session_id,
            "file_count": file_count,
            "total_issues": total_issues,
        })

    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


@require_http_methods(["GET"])
def result(request, session_id):
    if session_id not in _results_store:
        return render(request, "parser_app/error.html", {"message": "Session not found or already downloaded."}, status=404)
    return render(request, "parser_app/result.html", {"session_id": session_id})


@require_http_methods(["GET"])
def download(request, session_id):
    csv_bytes = _results_store.pop(session_id, None)
    if csv_bytes is None:
        return HttpResponse("File not found or already downloaded.", status=404)

    response = HttpResponse(csv_bytes, content_type="text/csv")
    response["Content-Disposition"] = 'attachment; filename="extracted_issues.csv"'
    return response
