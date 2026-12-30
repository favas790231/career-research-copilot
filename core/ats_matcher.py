from pydantic import BaseModel, Field
from core.llm import smart_llm


class ATSResult(BaseModel):
    match_score: int = Field(description="ATS match score from 0 to 100")
    summary: str = Field(description="Brief 2-3 sentence overall match summary")
    matched_skills: list[str] = Field(description="Skills present in both resume and JD")
    missing_skills: list[str] = Field(description="Skills required/preferred in JD but missing from resume")
    improvement_tips: list[str] = Field(description="Short, actionable tips to improve the resume for this JD")


def analyze_resume_against_jd(resume_text: str, jd_text: str) -> ATSResult:
    structured_llm = smart_llm.with_structured_output(ATSResult, method="json_mode")

    prompt = f"""You are an expert ATS (Applicant Tracking System) evaluator.
Compare the candidate's resume against the job description and return a valid JSON object with EXACTLY these keys:
- "match_score": integer from 0 to 100
- "summary": concise 2-sentence overview of the match
- "matched_skills": list of key skills found in both (max 12 items)
- "missing_skills": list of required or preferred skills missing from the resume (max 8 items)
- "improvement_tips": list of 3 to 5 concise, actionable tips (under 15 words each)

Resume:
{resume_text}

Job Description:
{jd_text}
"""
    return structured_llm.invoke(prompt)