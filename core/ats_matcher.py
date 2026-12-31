from typing import List
from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate

from core.llm import get_llm


class ATSResult(BaseModel):
    match_score: int = Field(
        description="ATS match score between 0 and 100 based strictly on resume vs JD alignment."
    )
    matched_skills: List[str] = Field(
        description="Skills, tools, and qualifications explicitly present in both the resume and JD."
    )
    missing_skills: List[str] = Field(
        description="Important skills, tools, or requirements from the JD that are missing from the resume."
    )
    strengths: List[str] = Field(
        description="Key strengths in the candidate's resume relevant to this role."
    )
    improvement_tips: List[str] = Field(
        description="Specific, actionable bullet-point improvements to increase ATS match for this JD."
    )
    summary: str = Field(
        description="Concise 2-3 sentence overall evaluation of candidate fit."
    )


def analyze_resume_against_jd(resume_text: str, jd_text: str) -> ATSResult:
    """
    Compare resume text against a Job Description using structured output
    with automatic Groq model fallback (120b -> 20b).
    """
    prompt_template = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are an expert technical recruiter and ATS (Applicant Tracking System) evaluator. "
                "Analyze the provided resume strictly against the provided job description. "
                "Do not invent skills or experience not explicitly supported by the resume.",
            ),
            (
                "human",
                "### Resume Text:\n{resume_text}\n\n"
                "### Job Description:\n{jd_text}\n\n"
                "Provide a fair, evidence-based ATS evaluation matching the required schema.",
            ),
        ]
    )

    structured_llm = get_llm(temperature=0, structured_schema=ATSResult)
    chain = prompt_template | structured_llm

    return chain.invoke(
        {
            "resume_text": resume_text.strip(),
            "jd_text": jd_text.strip(),
        }
    )