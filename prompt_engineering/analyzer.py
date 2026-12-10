from __future__ import annotations

import io
import os
import zipfile
from pathlib import Path
from typing import Optional
import xml.etree.ElementTree as ET

import pymupdf
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field

# Load .env from project root (parent of prompt_engineering)
ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(dotenv_path=ROOT_DIR / ".env")


class JobDescription(BaseModel):
    job_title: str = Field(description="Name of the job role")
    technical_skills: list[str] = Field(
        default_factory=list,
        description="Technical skills required for the job",
    )
    soft_skills: list[str] = Field(
        default_factory=list,
        description="Soft skills required for the job",
    )
    educational_qualifications: list[str] = Field(
        default_factory=list,
        description="Educational qualifications required",
    )
    experience: str = Field(
        default="Not specified",
        description="Required experience, or Not specified",
    )
    key_responsibilities: list[str] = Field(
        default_factory=list,
        description="Main responsibilities of the job",
    )
    tools_and_technologies: list[str] = Field(
        default_factory=list,
        description="Tools and technologies mentioned",
    )
    important_keywords: list[str] = Field(
        default_factory=list,
        description="Important keywords from the job description",
    )


class JobMatchRecommendation(BaseModel):
    match_percentage: int = Field(
        ge=0,
        le=100,
        description="Overall job recommendation match percentage from 0 to 100 based on skills, experience, education, and responsibilities",
    )
    recommendation_verdict: str = Field(
        description="Short verdict label such as 'Highly Recommended', 'Recommended', 'Moderate Fit', or 'Low Match'"
    )
    summary: str = Field(
        description="Concise 2-3 sentence explanation of why this job is or is not recommended for the candidate"
    )
    matched_skills: list[str] = Field(
        default_factory=list,
        description="Skills, tools, and qualifications from the job description that match the resume",
    )
    missing_skills: list[str] = Field(
        default_factory=list,
        description="Important skills, tools, or requirements from the job description missing from the resume",
    )
    experience_alignment: str = Field(
        description="Brief assessment of how the candidate's experience aligns with the role"
    )
    education_alignment: str = Field(
        description="Brief assessment of how the candidate's education aligns with the role"
    )
    improvement_tips: list[str] = Field(
        default_factory=list,
        description="2-4 actionable recommendations for the candidate to improve fit or tailor their resume",
    )


JD_SYSTEM_PROMPT = """
You are an intelligent Job Description Analyzer Assistant.

Your task is to analyze job descriptions and extract important information in a structured format.

Identify:
1. Job title
2. Required technical skills
3. Required soft skills
4. Educational qualifications
5. Required experience
6. Key responsibilities
7. Tools and technologies
8. Important keywords

Keep answers clear, concise and professional.
Do not assume information that is not mentioned. If experience is not mentioned, return "Not specified".
""".strip()

FEW_SHOT_EXAMPLES = [
    {
        "role": "user",
        "content": """Job Description:
We are hiring a Data Analyst.

Requirements:
- Knowledge of Python and SQL
- Experience with Power BI
- Knowledge of Excel
- Strong analytical and communication skills
- Bachelor's degree in Computer Science""",
    },
    {
        "role": "assistant",
        "content": """Job Title: Data Analyst
Technical Skills: Python, SQL, Power BI, Excel
Soft Skills: Analytical thinking, Communication
Education: Bachelor's degree in Computer Science
Experience: Not specified
Key Responsibilities: Data analysis, Data visualization, Reporting
Tools: Python, SQL, Power BI, Excel
Keywords: Data Analysis, SQL, Python, Power BI, Excel, Data Visualization""",
    },
    {
        "role": "user",
        "content": """Job Description:
We need a Machine Learning Engineer.

Requirements:
- Python programming
- Machine Learning algorithms
- TensorFlow and Scikit-learn
- Knowledge of NLP
- Model deployment
- Good problem-solving skills
- Master's degree preferred
- 1-2 years of experience""",
    },
    {
        "role": "assistant",
        "content": """Job Title: Machine Learning Engineer
Technical Skills: Python, Machine Learning, NLP, TensorFlow, Scikit-learn, Model Deployment
Soft Skills: Problem-solving
Education: Master's degree preferred
Experience: 1-2 years
Key Responsibilities: Develop ML models, Implement NLP solutions, Deploy machine learning models
Tools: Python, TensorFlow, Scikit-learn
Keywords: Machine Learning, Python, NLP, TensorFlow, Model Deployment""",
    },
]

MATCH_SYSTEM_PROMPT = """
You are an expert Career Advisor and Technical Recruiter.

Compare the candidate's resume against the job description and its structured requirements.
Evaluate:
- Technical skills and tools overlap
- Experience level alignment
- Educational qualification alignment
- Domain and responsibility alignment

Compute a fair, realistic `match_percentage` from 0 to 100:
- 80-100: Strong match across core skills, tools, experience, and education ("Highly Recommended")
- 60-79: Good match with most core requirements met ("Recommended")
- 40-59: Partial match; candidate meets some requirements but has notable gaps ("Moderate Fit")
- 0-39: Low match; major core requirements are missing ("Low Match")

Be strictly factual based only on the provided resume and job description. Do not fabricate skills not present in the resume.
""".strip()


def get_model(temperature: float = 0.2) -> ChatGroq:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY is missing in .env")
    return ChatGroq(
        model="openai/gpt-oss-120b",
        groq_api_key=api_key,
        temperature=temperature,
    )


def extract_resume_text(filename: str, content: bytes) -> str:
    """Extract plain text from uploaded PDF, DOCX, TXT, or Markdown resume files."""
    ext = Path(filename).suffix.lower()

    if ext == ".pdf":
        text_parts: list[str] = []
        with pymupdf.open(stream=content, filetype="pdf") as doc:
            for page in doc:
                text_parts.append(page.get_text("text"))
        return "\n".join(text_parts).strip()

    if ext == ".docx":
        with zipfile.ZipFile(io.BytesIO(content)) as zf:
            if "word/document.xml" not in zf.namelist():
                raise ValueError("Invalid DOCX file: word/document.xml not found.")
            xml_bytes = zf.read("word/document.xml")
        root = ET.fromstring(xml_bytes)
        paragraphs: list[str] = []
        for para in root.iter():
            if para.tag.endswith("}p"):
                texts = [
                    node.text
                    for node in para.iter()
                    if node.tag.endswith("}t") and node.text
                ]
                if texts:
                    paragraphs.append("".join(texts))
        return "\n".join(paragraphs).strip()

    if ext in {".txt", ".md", ".rtf"}:
        return content.decode("utf-8", errors="replace").strip()

    raise ValueError(
        f"Unsupported file type '{ext}'. Please upload a PDF, DOCX, TXT, or MD file."
    )


def analyze_job_description(description: str) -> JobDescription:
    model = get_model(temperature=0.2)
    structured_llm = model.with_structured_output(JobDescription)
    messages = [
        {"role": "system", "content": JD_SYSTEM_PROMPT},
        *FEW_SHOT_EXAMPLES,
        {"role": "user", "content": f"Job Description:\n{description.strip()}"},
    ]
    return structured_llm.invoke(messages)


def evaluate_resume_match(
    description: str,
    structured_job: JobDescription,
    resume_text: str,
) -> JobMatchRecommendation:
    model = get_model(temperature=0.2)
    structured_matcher = model.with_structured_output(JobMatchRecommendation)
    user_prompt = (
        f"=== STRUCTURED JOB REQUIREMENTS ===\n"
        f"{structured_job.model_dump_json(indent=2)}\n\n"
        f"=== ORIGINAL JOB DESCRIPTION ===\n"
        f"{description.strip()}\n\n"
        f"=== CANDIDATE RESUME ===\n"
        f"{resume_text.strip()}"
    )
    messages = [
        {"role": "system", "content": MATCH_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    return structured_matcher.invoke(messages)


def analyze_all(
    description: str,
    resume_text: Optional[str] = None,
) -> tuple[JobDescription, Optional[JobMatchRecommendation]]:
    structured_job = analyze_job_description(description)
    match_result: Optional[JobMatchRecommendation] = None
    if resume_text and resume_text.strip():
        match_result = evaluate_resume_match(
            description=description,
            structured_job=structured_job,
            resume_text=resume_text,
        )
    return structured_job, match_result
