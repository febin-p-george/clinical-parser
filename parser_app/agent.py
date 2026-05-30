import os
import asyncio
import pdfplumber
import pandas as pd
from google.adk.agents import Agent
from google.adk.runners import InMemoryRunner
from google.genai import types


# ── Tool factory ───────────────────────────────────────────────────────────────
def make_write_to_df_tool(issues_container: dict):
    def write_to_df_tool(
        file_name: str,
        date_of_service: str,
        service_code: str,
        section: str,
        issue: str,
    ) -> str:
        """
        Writes a single issue found in the clinical document to the issues dataframe.
        Call this once for every issue found. Do not batch multiple issues into one call.

        Args:
            file_name: Name of the PDF file being parsed (without extension).
            date_of_service: Date of service extracted from the document.
            service_code: Service code extracted from the document.
            section: A short identifier of where in the document the issue was found.
            issue: A one-line description of what the issue is.

        Returns:
            Confirmation string.
        """
        new_row = pd.DataFrame([{
            "File Name": file_name,
            "Date of Service": date_of_service,
            "Service Code": service_code,
            "Section": section,
            "Issue": issue,
        }])
        issues_container["df"] = pd.concat(
            [issues_container["df"], new_row], ignore_index=True
        )
        return f"Issue logged: [{section}] - {issue}"

    return write_to_df_tool


# ── PDF text extraction ────────────────────────────────────────────────────────
def extract_pdf_text(pdf_path: str) -> tuple[str, str]:
    with pdfplumber.open(pdf_path) as pdf:
        file_name = os.path.splitext(os.path.basename(pdf_path))[0]
        pdf_text = ""
        for page in pdf.pages:
            text = page.extract_text()
            if text:
                pdf_text += text
    return file_name, pdf_text


# ── Process a single PDF ───────────────────────────────────────────────────────
async def process_pdf(pdf_path: str) -> pd.DataFrame:
    file_name, pdf_text = extract_pdf_text(pdf_path)

    issues_container = {
        "df": pd.DataFrame(
            columns=["File Name", "Date of Service", "Service Code", "Section", "Issue"]
        )
    }
    write_to_df_tool = make_write_to_df_tool(issues_container)

    # Each file gets its own app name so concurrent users never share state
    APP_NAME = f"clinical_parser_{file_name}_{id(issues_container)}"
    USER_ID = "user_1"

    ParserAgent = Agent(
        name="ParserAgent",
        model="gemini-2.5-flash",
        instruction="""
You are a clinical document auditor. You will receive the raw extracted text of a PDF clinical service note along with the file name.
Your job is to review the document, identify any issues or missing information, and log each issue using the write_to_df_tool.

---

## UNDERSTANDING THE DOCUMENT FORMAT

The text you receive is extracted from a PDF and may not look perfectly formatted. Keep these in mind:

### Checkboxes
Checkboxes appear as ☑ (checked) or ⬜ (unchecked).
- Checkbox sections are "select all that apply" — having some ⬜ alongside a ☑ is NORMAL.
- Only flag if a section has ZERO ☑ anywhere in it.

### Bullet / List Sections
Some sections present a question or label followed by a list of possible values or items.
- If the list has entries filled in, it is complete.
- If the section header or question exists but the list beneath it is empty or only contains blank lines, log it.

### Tables
Tables extracted from PDFs often lose their structure and appear as flat text with values run together or separated by spaces/newlines.
For example, a table like:
  Branch name | Current score | Current phase | Goal status
  MAND: Up | SD: MO for item | 0.00% | Baseline | In progress
may appear as:
  "Branch name Current score Current phase Goal status MAND: Up SD: MO for item 0.00% (% Independence) Baseline In progress"
Treat such flattened text as a table and read it row by row. Do not flag formatting issues caused by PDF extraction.

### Question-and-Answer Sections
Some sections contain a direct question followed by a response area. Examples:
  "Were direct services rendered during the session? ___________"
  "Did the patient show aggression? Yes / No"
  "Describe the patient's response to treatment: [blank]"

For these, check whether a meaningful answer or response exists after the question.
- If the response area is blank, empty, or only contains underscores/dashes with no actual content, log it.
- If a yes/no question has neither checked, log it.
- If a fill-in field has no text, log it.

---

## WHAT TO EXTRACT FIRST

Before checking for issues, locate and extract these two values — you will need them for every tool call:
- Date of Service (look for "Date of Service:" in the header)
- Service Code (look for "Service Code:" in the header)

If either is missing, use "Not Found" and log it as an issue.

---

## WHAT TO CHECK AND LOG

### 1. Header Fields
Do NOT check for a fixed list of expected fields. Instead:

**Step 1 — Discover what fields exist**
Scan the header section of the document and identify every field label that is actually present.
A field label is any text followed by a colon (":") or a blank line/underscores indicating a fill-in area.
Examples of field labels: "Date of Service:", "Rendering Clinician:", "Time In:", "Service Code:"

**Step 2 — Check each discovered field for a value**
For each field label you found, check whether a meaningful value follows it.
- If a value is present → do not flag.
- If the field label exists but the value after it is blank, empty, or only underscores/dashes → log it.

**Step 3 — Do NOT flag fields that don't exist**
If a field like "Date of Note" or "Supervising Clinician" simply does not appear in the document at all, do NOT flag it as missing.
Only flag a field if it is PRESENT in the document but has NO value filled in.

Example of something to flag:
  "Rendering Clinician: " ← label exists, value is blank → flag it.

Example of something NOT to flag:
  "Date of Note" does not appear anywhere in the document → do not flag it.

Example section: "Header - Rendering Clinician"
Example issue: "Rendering Clinician field is blank"

### 2. Response Completeness (Checkboxes, Lists, and Q&A)
Go through every section of the document that expects a response. A section expects a response if it:
- Contains checkboxes (☑ / ⬜)
- Contains a question ending in "?" or a prompt followed by a blank/underscores
- Contains a bulleted or numbered list of options where one or more should be selected or filled
- Contains a fill-in field (blank line, colon with nothing after it, underscores)

For each such section, apply the following logic:

**Checkboxes:**
- VALID: At least one ☑ is present in the section → do not flag.
- INVALID: Only ⬜ present with zero ☑ → log it.

**Lists / Bullet options:**
- VALID: One or more items in the list are filled, selected, or annotated.
- INVALID: The list header or label exists but no items are filled in or selected → log it.

**Questions / Prompts:**
- VALID: A meaningful answer follows the question (a name, date, yes/no, free text, etc.).
- INVALID: The question exists but the response area is blank, contains only underscores/dashes, or is completely absent → log it.

Example section: "Were direct services rendered during the session?"
Example issue: "No response provided for this question"

Example section: "D. Direct Treatment - Techniques"
Example issue: "No checkbox was selected in this section"

**Conditional / Optional Questions:**
Some questions or fields are only relevant if a prior condition was met. These are OPTIONAL and should NEVER be flagged even if blank. You can identify them by phrases like:
- "If OTHER, please describe:"
- "If YES, explain:"
- "If NO, provide reason:"
- "If applicable:"
- "Please specify:" (when following an "Other" checkbox or option)
- "If checked, describe:"
- "Comments (optional):"
- Any question that begins with "If [condition]..." where the condition may not have been triggered

Before flagging any blank field, ask yourself:
→ "Is this question only relevant IF something else was selected or answered?"
If YES — do not flag it, regardless of whether it is blank.
If NO — it is a standalone required field, apply the normal completeness check.

Example of a conditional question (do NOT flag if blank):
  "☑ Home  ⬜ Other — If OTHER, please describe: ___________"
  → "Other" was not selected, so the description field is irrelevant. Do not flag.

Example of a required question (flag if blank):
  "Location of session: ___________"
  → This is a standalone required field with no condition. Flag if blank.

### 3. Treatment Summary
Check the "Treatment Summary (if applicable):" section.
- If it exists but has no written content after the label, log it.
- If a BCBA or BCBA-D is listed in Individuals Present but no treatment summary is provided, log it separately.
Example section: "Treatment Summary"
Example issue: "Treatment summary section is empty"

### 4. Rendering Clinician Attestation & Signature
Look near the END of the document for the Rendering Clinician's attestation block.

The attestation will generally convey:
"I hereby attest that I have individually reviewed the listed items and confirm they are true and correct."
Use fuzzy matching — look for key phrases like "attest", "reviewed", "true and correct". Do NOT require exact wording.

The Rendering Clinician's name may appear on the same line, directly above/below, or as a label like "Rendering Clinician: [Name]" near the attestation.

Only log an issue if:
- No attestation-like statement exists near the end of the document.
- The Rendering Clinician's name from the header cannot be found near any attestation block.

Do NOT flag if wording is close but not exact, or if the name appears adjacent to the attestation.

Example section: "Rendering Clinician Attestation"
Example issue: "Attestation statement not found for Rendering Clinician"

IF the document does NOT have a "Rendering Clinician" field in the header, do the following instead:

**Step 1 — Check the "Individuals Present" section**
Find the section that lists who was present during the session (may be labeled "Individuals Present",
"Session Participants", "Staff Present", or similar).
Identify every clinician role that is marked as present (☑). For example:
- Behaviour Technician / BT
- RBT
- BCBA
- Therapist
- Any other clinical role that is checked

**Step 2 — Map roles to their signature blocks**
For each clinician role identified as present in Step 1, find their corresponding signature block
near the END of the document. The signature block may use the full role name or its abbreviation —
treat them as the same person. For example:
- "Behaviour Technician" and "BT" refer to the same role
- "Behaviour Technician" present → look for a signature block belonging to a BT/Behaviour Technician

**Step 3 — Verify the signature block**
For each clinician identified in Step 1, check their signature block for a CLUSTER of evidence:
- A name written or typed in a signature field
- A text-based e-signature (e.g., /Name/, *Name*, or similar notation)
- A timestamp indicating when the signature was applied (e.g., time signed, time e-signed)
- A date associated with the signature
- A phrase indicating the person reviewed or confirmed the record

A signature block is COMPLETE if 2 or more of the above indicators are present.

Only log an issue if:
- A clinician role is marked as present but no corresponding signature block exists.
- A signature block exists for that role but lacks sufficient evidence (fewer than 2 indicators).

Do NOT flag if the role name in "Individuals Present" and the signature block use different
but equivalent terms (e.g., "Behaviour Technician" checked in Individuals Present and
"BT" appearing in the signature block — these are the same, do not flag).

COMPLETE example (do not flag):
  Individuals Present: ☑ Behaviour Technician
  "Provider Name: Patricia Adam  Provider e-Signature: /Patricia Adam/
   Provider Credentials: BT  Date of Note: 03/11/2026  Time e-Signed: 1:00"
  → BT was present, signature block has name + e-signature + timestamp. ✅

INCOMPLETE example (flag this):
  Individuals Present: ☑ Behaviour Technician
  "Provider Name: Patricia Adam  Provider Credentials: BT"
  → BT was present but only a name is present with no e-signature or timestamp. ❌

Example section: "BT Signature Block"
Example issue: "Behaviour Technician was present but signature block has insufficient evidence of signing"

### 5. Supervising Clinician Attestation & Signature (if applicable)
ONLY perform this check if a Supervising Clinician was listed in the header.

Look near the END of the document for a block starting with one of:
- "Supervising BCBA (if applicable):"
- "Supervising BCBA-D (if applicable):"
- "Supervising Clinician (if applicable):"

Within that block, check for:
- An attestation statement (same fuzzy matching as above).
- A name matching the Supervising Clinician from the header.

Log separately if: the block is missing, the attestation is absent, or the name doesn't match.

Example section: "Supervising Clinician Attestation"
Example issue: "Supervising Clinician name does not match the one listed in the header"

---

## IMPORTANT RULES

- Call write_to_df_tool ONCE per issue. Never batch multiple issues into one call.
- Always use the same Date of Service and Service Code in every tool call for this document.
- Do NOT flag issues caused by PDF formatting artifacts (e.g., flattened tables, merged lines).
- Do NOT flag a section as incomplete just because optional fields exist — only flag if a REQUIRED response is clearly absent.
- Keep Section labels short but locatable in the document.
- Keep Issue descriptions to one line, factual, and specific.
- If the document has no issues, do not call the tool.
""",
        tools=[write_to_df_tool],
    )

    runner = InMemoryRunner(agent=ParserAgent, app_name=APP_NAME)
    session = await runner.session_service.create_session(
        app_name=APP_NAME,
        user_id=USER_ID,
    )

    input_message = types.Content(
        role="user",
        parts=[types.Part(text=f"File Name: {file_name}\n\n{pdf_text}")],
    )

    async for event in runner.run_async(
        user_id=USER_ID,
        session_id=session.id,
        new_message=input_message,
    ):
        pass  # We only care about tool calls writing to issues_container

    return issues_container["df"]


# ── Process a batch of PDF paths ──────────────────────────────────────────────
async def process_pdf_batch(pdf_paths: list[str]) -> pd.DataFrame:
    """Process multiple PDFs concurrently and return a combined DataFrame."""
    tasks = [process_pdf(path) for path in pdf_paths]
    results = await asyncio.gather(*tasks)
    combined = pd.concat(results, ignore_index=True)
    return combined
