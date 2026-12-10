from langchain_groq import ChatGroq
import os
from dotenv import load_dotenv
from pydantic import BaseModel, Field

load_dotenv()
GROQ_API_KEY=os.getenv("GROQ_API_KEY")
model = ChatGroq(
    model="openai/gpt-oss-120b",
    groq_api_key=GROQ_API_KEY,
    temperature=0.7
)


messages = [
    {
        "role": "system",
        "content": """
        You are an intelligent Job Description Analyzer Assistant.

        Your task is to analyze job descriptions and extract
        important information in a structured format.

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
        Do not assume information that is not mentioned.
        """
    },

    # Example 1
    {
        "role": "user",
        "content": """
        Job Description:
        We are hiring a Data Analyst.

        Requirements:
        - Knowledge of Python and SQL
        - Experience with Power BI
        - Knowledge of Excel
        - Strong analytical and communication skills
        - Bachelor's degree in Computer Science
        """
    },
    {
        "role": "assistant",
        "content": """
        Job Title: Data Analyst

        Technical Skills:
        - Python
        - SQL
        - Power BI
        - Excel

        Soft Skills:
        - Analytical thinking
        - Communication

        Education:
        - Bachelor's degree in Computer Science

        Experience:
        - Not specified

        Key Responsibilities:
        - Data analysis
        - Data visualization
        - Reporting

        Tools:
        - Python, SQL, Power BI, Excel

        Keywords:
        Data Analysis, SQL, Python, Power BI,
        Excel, Data Visualization
        """
    },

    # Example 2
    {
        "role": "user",
        "content": """
        Job Description:
        We need a Machine Learning Engineer.

        Requirements:
        - Python programming
        - Machine Learning algorithms
        - TensorFlow and Scikit-learn
        - Knowledge of NLP
        - Model deployment
        - Good problem-solving skills
        - Master's degree preferred
        - 1-2 years of experience
        """
    },
    {
        "role": "assistant",
        "content": """
        Job Title: Machine Learning Engineer

        Technical Skills:
        - Python
        - Machine Learning
        - NLP
        - TensorFlow
        - Scikit-learn
        - Model Deployment

        Soft Skills:
        - Problem-solving

        Education:
        - Master's degree preferred

        Experience:
        - 1-2 years

        Key Responsibilities:
        - Develop ML models
        - Implement NLP solutions
        - Deploy machine learning models

        Tools:
        - Python, TensorFlow, Scikit-learn

        Keywords:
        Machine Learning, Python, NLP,
        TensorFlow, Model Deployment
        """
    },

    # Actual user input
    {
        "role": "user",
        "content": """
        Job Description:
        We are looking for a Junior Data Scientist.

        Requirements:
        - Python and SQL
        - Pandas and NumPy
        - Machine Learning fundamentals
        - Power BI
        - Good communication skills
        - MCA or Bachelor's degree
        - Freshers can apply
        """
    }
]
class JobDescription(BaseModel):

    job_title: str = Field(description="Name of the job role")

    technical_skills: list[str] = Field(
        description="Technical skills required for the job"
    )

    soft_skills: list[str] = Field(
        description="Soft skills required for the job"
    )

    educational_qualifications: list[str] = Field(
        description="Educational qualifications required"
    )

    experience: str = Field(
        description="Required experience, or Not specified"

    )

    key_responsibilities: list[str] = Field(
        description="Main responsibilities of the job"
    )

    tools_and_technologies: list[str] = Field(
        description="Tools and technologies mentioned"
    )

    important_keywords: list[str] = Field(
        description="Important keywords from the job description"
    )

Structured_output=model.with_structured_output(JobDescription)

response = Structured_output.invoke(messages)

print("\nJOB DESCRIPTION ANALYSIS")
print("========================")

print("Job Title:", response.job_title)

print("Technical Skills:", response.technical_skills)

print("Soft Skills:", response.soft_skills)

print("Education:", response.educational_qualifications)

print("Experience:", response.experience)

print("Responsibilities:", response.key_responsibilities)

print("Tools:", response.tools_and_technologies)

print("Keywords:", response.important_keywords)
