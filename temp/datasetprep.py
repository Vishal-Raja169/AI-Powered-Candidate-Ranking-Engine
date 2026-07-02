import random
import uuid
from faker import Faker
import pandas as pd

fake = Faker("en_IN")

# -------------------------
# Configuration
# -------------------------

NUM_CANDIDATES = 30000

LOCATIONS = [
    "Bangalore","Chennai","Hyderabad","Pune","Mumbai",
    "Delhi","Noida","Gurgaon","Kochi","Coimbatore",
    "Ahmedabad","Kolkata","Remote"
]

EDUCATION = [
    "B.E Computer Science",
    "B.Tech Information Technology",
    "B.E Electronics",
    "B.E Electrical",
    "M.Tech Computer Science",
    "MCA",
    "B.Sc Computer Science",
    "BCA"
]

ROLES = [
    "Software Engineer",
    "Backend Developer",
    "Frontend Developer",
    "Full Stack Developer",
    "Embedded Engineer",
    "DevOps Engineer",
    "Cloud Engineer",
    "Data Engineer",
    "Data Scientist",
    "ML Engineer",
    "QA Engineer",
    "Automation Engineer",
    "Cybersecurity Engineer",
    "Android Developer",
    "iOS Developer"
]

CERTIFICATIONS = [
    "AWS Certified Developer",
    "AWS Solution Architect",
    "Microsoft Azure AZ-900",
    "Google Cloud Associate",
    "Docker Certified",
    "Kubernetes CKA",
    "RHCE",
    "CEH",
    "CISSP",
    "CompTIA Security+",
    "ISTQB",
    "Oracle Java Professional",
    "None"
]

SKILLS = [
"Python","Java","C","C++","C#","Go","Rust","Kotlin",
"Swift","PHP","Ruby","JavaScript","TypeScript",

"React","Angular","Vue","Next.js","Node.js","Express",

"Spring Boot","Hibernate","Django","FastAPI","Flask",

".NET","ASP.NET","Laravel",

"TensorFlow","PyTorch","OpenCV","Scikit-learn",

"SQL","PostgreSQL","MySQL","MongoDB","Redis","Oracle",

"AWS","Azure","GCP",

"Docker","Kubernetes","Jenkins","Git","GitHub","GitLab",

"Linux","Bash","Terraform","Ansible",

"Kafka","RabbitMQ",

"REST API","GraphQL",

"HTML","CSS","Bootstrap","Tailwind",

"CAN","LIN","AUTOSAR","Embedded C","RTOS",

"Secure Boot","HSM","Cryptography",

"ISO26262","ISO21434",

"MATLAB","Simulink",

"Selenium","Playwright","Cypress",

"Power BI","Tableau",

"Spark","Hadoop",

"Microservices","CI/CD"
]


# -------------------------
# Resume Generator
# -------------------------

def generate_resume(name, role, skills, exp):

    paragraphs = []

    paragraphs.append(
        f"{name} is a highly motivated {role} "
        f"with {exp} years of professional experience "
        f"in software engineering."
    )

    paragraphs.append(
        f"Strong expertise in {', '.join(skills[:6])}. "
        f"Worked on enterprise applications following Agile methodology."
    )

    paragraphs.append(
        "Designed scalable architectures, improved application "
        "performance, optimized databases, collaborated with cross-functional "
        "teams, and delivered production-ready software."
    )

    paragraphs.append(
        "Experienced in code reviews, debugging, testing, CI/CD pipelines, "
        "cloud deployment, containerization, monitoring and automation."
    )

    paragraphs.append(
        "Excellent communication skills with leadership experience, "
        "problem-solving ability and continuous learning mindset."
    )

    return " ".join(paragraphs)


# -------------------------
# Candidate Generator
# -------------------------

rows = []

for i in range(NUM_CANDIDATES):

    experience = random.randint(0,20)

    current_ctc = round(random.uniform(3,35),2)

    expected_ctc = round(current_ctc*random.uniform(1.1,1.5),2)

    selected_skills = random.sample(SKILLS, random.randint(6,12))

    role = random.choice(ROLES)

    name = fake.name()

    rows.append({

        "Candidate_ID":str(uuid.uuid4()),

        "Name":name,

        "Email":fake.email(),

        "Phone":fake.phone_number(),

        "Location":random.choice(LOCATIONS),

        "Preferred_Location":random.choice(LOCATIONS),

        "Experience_Years":experience,

        "Education":random.choice(EDUCATION),

        "Current_Role":role,

        "Skills":", ".join(selected_skills),

        "Certification":random.choice(CERTIFICATIONS),

        "Current_CTC_LPA":current_ctc,

        "Expected_CTC_LPA":expected_ctc,

        "Notice_Period_Days":random.choice([0,15,30,45,60,90]),

        "Resume_Summary":generate_resume(
            name,
            role,
            selected_skills,
            experience
        )
    })

# -------------------------
# Save
# -------------------------

df = pd.DataFrame(rows)

df.to_csv("candidates.csv", index=False)

df.to_excel("candidates.xlsx", index=False)

print(df.head())

print(f"\nGenerated {len(df)} candidates successfully.")