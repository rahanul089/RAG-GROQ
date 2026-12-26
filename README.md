# 🤖 RAG-Groq: LLM-Based Chatbot & Performance Benchmarking

### Retrieval-Augmented Generation (RAG) with Groq API and GPT-OSS Models

<p align="center">
  <strong>Reducing LLM Hallucinations Through Context-Aware Information Retrieval</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/Groq-API-F55036?style=for-the-badge" alt="Groq">
  <img src="https://img.shields.io/badge/Scikit--Learn-TF--IDF-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="Scikit-learn">
  <img src="https://img.shields.io/badge/LLM-GPT--OSS-black?style=for-the-badge" alt="GPT OSS">
  <img src="https://img.shields.io/badge/Project-NLP%20Lab-blueviolet?style=for-the-badge" alt="NLP Lab">
</p>

---

## 📌 Table of Contents

- [Overview](#-overview)
- [Problem Statement](#-problem-statement)
- [Project Objectives](#-project-objectives)
- [How RAG Works](#-how-rag-works)
- [System Architecture](#-system-architecture)
- [Technology Stack](#-technology-stack)
- [Models Evaluated](#-models-evaluated)
- [Knowledge Base](#-knowledge-base)
- [Implementation](#-implementation)
- [Benchmark Methodology](#-benchmark-methodology)
- [Experimental Results](#-experimental-results)
- [Key Findings](#-key-findings)
- [Project Structure](#-project-structure)
- [Getting Started](#-getting-started)
- [Configuration](#-configuration)
- [Limitations](#-limitations)
- [Future Improvements](#-future-improvements)
- [Academic Information](#-academic-information)
- [Author](#-author)

---

## 📖 Overview

**RAG-Groq** is an experimental Natural Language Processing project that explores how Retrieval-Augmented Generation (RAG) can improve the factual accuracy of Large Language Models (LLMs).

The project develops a campus-information chatbot using the Groq API and compares two models:

- `openai/gpt-oss-20b`
- `openai/gpt-oss-120b`

The experiment evaluates each model under two conditions:

1. **RAG OFF:** The LLM answers questions using its existing knowledge without additional campus information.
2. **RAG ON:** The system retrieves relevant information from a predefined knowledge base and provides it as context to the LLM.

For information retrieval, the project uses **TF-IDF vectorization and cosine similarity** to identify the most relevant campus fact for each question.

The main goal is to demonstrate how external knowledge can help LLMs produce more reliable answers when dealing with specific information they may not know.

---

## 🎯 Problem Statement

Large Language Models can generate fluent and convincing answers even when they do not have access to the correct information.

This behavior is commonly known as **AI Hallucination**.

For example, if a user asks:

> When does the Green University library open?

An LLM without campus-specific information may generate an incorrect opening time.

To address this issue, this project introduces a retrieval-based approach that searches a predefined campus knowledge base before generating an answer.

Instead of relying entirely on the model's internal knowledge, the chatbot provides relevant information directly to the LLM.

---

## 🎯 Project Objectives

- Develop a simple campus-information chatbot using Groq.
- Implement document retrieval using TF-IDF.
- Apply cosine similarity to identify relevant information.
- Integrate retrieved information into LLM prompts.
- Compare GPT-OSS 20B and GPT-OSS 120B.
- Evaluate model performance with and without RAG.
- Measure answer accuracy and average response time.
- Observe how external knowledge affects hallucination.

---

## 🧠 How RAG Works

Retrieval-Augmented Generation combines information retrieval with text generation.

It has two main stages:

1. **Retrieval:** Find the most relevant information from an external knowledge source.
2. **Generation:** Give the retrieved information to an LLM so it can generate a context-aware answer.

### RAG Architecture

```mermaid
flowchart TD
    A["User Question"] --> B["TF-IDF Vectorizer"]
    B --> C["Cosine Similarity"]
    C --> D["Knowledge Base"]
    D --> E["Retrieve Best Matching Fact"]
    E --> F["Build Context-Aware Prompt"]
    F --> G["Groq API"]
    G --> H["GPT-OSS Model"]
    H --> I["Generated Answer"]
    I --> J["Answer Evaluation"]
```

### RAG OFF vs RAG ON

| RAG OFF | RAG ON |
|---|---|
| No external knowledge | Uses retrieved information |
| Depends on model knowledge | Uses relevant context |
| May generate incorrect facts | Can answer using provided facts |
| No retrieval stage | TF-IDF retrieval stage |

### Simple Example

**User Question:**

"When does the campus shuttle leave?"

<details>
<summary><strong>Without RAG</strong></summary>

The model may generate an incorrect answer based on its general knowledge.

Example: The shuttle departs at 7:00 AM.

</details>

<details>
<summary><strong>With RAG</strong></summary>

The retrieval system finds:

`The campus shuttle leaves at 4:15 PM.`

The retrieved fact is passed to the LLM, which generates:

"The campus shuttle leaves at 4:15 PM."

</details>

---

## 🏗️ System Architecture

The project follows a simple retrieval-and-generation pipeline.

### Main Components

| Component | Responsibility |
|---|---|
| Knowledge Base | Stores predefined campus facts |
| TF-IDF Vectorizer | Converts text into numerical vectors |
| Cosine Similarity | Measures question-to-fact similarity |
| Retriever | Selects the most relevant fact |
| Prompt Builder | Combines retrieved context with the question |
| Groq API | Sends requests to the selected LLM |
| GPT-OSS | Generates natural-language answers |
| Evaluator | Checks correctness and response time |

### Retrieval Formula

Cosine similarity measures the similarity between two vectors.

\[
\text{Similarity}(A,B)=
\frac{A\cdot B}{\|A\|\|B\|}
\]

The retriever selects the fact with the highest similarity score.

\[
\text{Best Fact}=\arg\max_i \text{Similarity}(Q,F_i)
\]

Where:

- \(Q\) = User question vector.
- \(F_i\) = Knowledge-base fact vector.
- Similarity = Cosine similarity score.

---

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Google Colab / Jupyter Notebook | Development and experimentation |
| Groq API | LLM inference |
| GPT-OSS 20B | Language generation |
| GPT-OSS 120B | Language generation |
| Scikit-learn | TF-IDF and cosine similarity |
| Pandas | Experimental result management |
| Matplotlib | Visualization library |
| Regular Expressions | Answer validation |
| ReportLab | PDF report generation |

---

## 🤖 Models Evaluated

The experiment compares two GPT-OSS models through Groq.

### 1. GPT-OSS 20B

A 20-billion-parameter open-weight language model.

**Experiment:** Evaluate factual accuracy and response time with and without retrieved context.

### 2. GPT-OSS 120B

A larger 120-billion-parameter model.

**Experiment:** Compare its performance against GPT-OSS 20B under identical experimental conditions.

### Model Comparison

| Feature | GPT-OSS 20B | GPT-OSS 120B |
|---|---|---|
| Model Size | 20B | 120B |
| Provider | Groq API | Groq API |
| RAG Support | Yes | Yes |
| Evaluation | Accuracy and time | Accuracy and time |

---

## 📚 Knowledge Base

The experiment uses five predefined campus-related facts.

| No. | Campus Information | Correct Answer |
|---|---|---|
| 01 | Library opening time | 9:30 AM |
| 02 | Campus shuttle departure | 4:15 PM |
| 03 | ID card replacement fee | BDT 250 |
| 04 | Computer lab location | Room A-305 |
| 05 | Sports club meeting day | Wednesday |

**Important:** These are synthetic experimental facts created for the laboratory experiment. They should not be treated as verified official university information.

### Test Questions

1. When does the library open?
2. When does the campus shuttle leave?
3. What is the ID card replacement fee?
4. Where is the computer lab?
5. Which day does the sports club meet?

---

## ⚙️ Implementation

### Step 1: Prepare the Knowledge Base

```python
FACTS = [
    "The library opens at 9:30 AM.",
    "The campus shuttle leaves at 4:15 PM.",
    "ID card replacement costs BDT 250.",
    "The computer lab is in Room A-305.",
    "The sports club meets on Wednesday."
]
```

### Step 2: Implement TF-IDF Retrieval

```python
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

vectorizer = TfidfVectorizer(stop_words="english")

fact_vectors = vectorizer.fit_transform(FACTS)

def retrieve(question):

    question_vector = vectorizer.transform([question])

    scores = cosine_similarity(
        question_vector,
        fact_vectors
    )[0]

    best = scores.argmax()

    return FACTS[best], scores[best]
```

### Step 3: Generate Answers Using Groq

The retrieved information is added to the prompt when RAG is enabled.

```python
SYSTEM_PROMPT = (
    "You are a campus help chatbot. "
    "Answer in one short sentence."
)

def ask(model_id, question, use_rag):

    content = question

    if use_rag:
        fact, score = retrieve(question)

        content = (
            f"Use this campus information to answer.\n"
            f"Information: {fact}\n"
            f"Question: {question}"
        )

    response = client.chat.completions.create(
        model=model_id,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": content}
        ],
        temperature=0,
        max_completion_tokens=512,
        reasoning_effort="low",
        include_reasoning=False
    )

    return response.choices[0].message.content
```

*The notebook includes additional retry handling, timing, and result collection.*

---

## 📊 Benchmark Methodology

The experiment follows a controlled comparison.

### Experimental Configuration

| Parameter | Setting |
|---|---|
| Models | GPT-OSS 20B and GPT-OSS 120B |
| RAG Conditions | ON and OFF |
| Total Questions | 5 |
| Total Evaluated Answers | 20 |
| Temperature | 0 |
| Reasoning Effort | Low |
| Maximum Completion Tokens | 512 |
| Chat History | Disabled |
| Retrieval Method | TF-IDF + Cosine Similarity |
| Evaluation | Binary correctness (0 or 1) |

### Experimental Combinations

| Model | RAG | Questions |
|---|---|---:|
| GPT-OSS 20B | OFF | 5 |
| GPT-OSS 20B | ON | 5 |
| GPT-OSS 120B | OFF | 5 |
| GPT-OSS 120B | ON | 5 |
| **Total** | | **20** |

### Evaluation Metrics

**1. Accuracy**

\[
Accuracy=\frac{Correct\ Answers}{Total\ Questions}\times100
\]

**2. Average Response Time**

\[
T_{avg}=\frac{\sum_{i=1}^{n}T_i}{n}
\]

The response-time measurement includes retrieval time when RAG is enabled.

**3. Binary Scoring**

- `1` = Correct answer.
- `0` = Incorrect answer.

---

## 📈 Experimental Results

The following results were obtained from the laboratory experiment.

### Benchmark Comparison

| Model | RAG | Correct / 5 | Accuracy | Avg. Time |
|---|---|---:|---:|---:|
| GPT-OSS 20B | OFF | 0 | 0% | 0.186 s |
| GPT-OSS 20B | ON | 5 | 100% | 0.221 s |
| GPT-OSS 120B | OFF | 0 | 0% | 0.263 s |
| GPT-OSS 120B | ON | 5 | 100% | 0.188 s |

### Accuracy Comparison

<details>
<summary><strong>View accuracy comparison</strong></summary>

| Model | Without RAG | With RAG |
|---|---:|---:|
| GPT-OSS 20B | 0% | 100% |
| GPT-OSS 120B | 0% | 100% |

</details>

### Average Response Time

<details>
<summary><strong>View response-time comparison</strong></summary>

| Model | Average Time |
|---|---:|
| GPT-OSS 20B | 0.204 seconds |
| GPT-OSS 120B | 0.226 seconds |

</details>

### Key Experimental Observation

<badge color="success">100% accuracy with RAG</badge>

Both models answered all five questions correctly when the relevant campus information was provided through retrieval.

Without RAG, both models scored 0% on the five-question test.

**Interpretation:** Providing relevant external information significantly improved factual correctness in this controlled experiment.

---

## 🔍 Key Findings

### 1. RAG Improved Factual Accuracy

Both models achieved 100% accuracy with RAG, compared with 0% without RAG.

This demonstrates the importance of providing external information when a task requires specific facts unavailable to the model.

### 2. Model Size Was Not the Main Factor

Although GPT-OSS 120B is significantly larger than GPT-OSS 20B, both achieved identical accuracy under the tested RAG conditions.

### 3. Smaller Model Was Faster Overall

GPT-OSS 20B had a lower overall average response time:

- GPT-OSS 20B: 0.204 seconds.
- GPT-OSS 120B: 0.226 seconds.

### 4. Retrieval Adds Useful Context

TF-IDF and cosine similarity successfully identified the expected campus facts for the five test questions.

---

## 📁 Project Structure

```text
RAG-Groq/
│
├── RAG_Groq.ipynb
│   └── Main implementation and experiments
│
├── 232002089_NLP_Lab_Report_02.pdf
│   └── Academic lab report and results
│
└── README.md
    └── Project documentation
```

---

## 🚀 Getting Started

### Prerequisites

- Python 3.10+
- Groq API key
- Google Colab or Jupyter Notebook
- Internet connection

### 1. Clone the Repository

```bash
git clone https://github.com/reshad89/rag-groq.git
```

```bash
cd rag-groq
```

*Replace the repository URL if your GitHub repository uses a different name.*

### 2. Install Dependencies

```bash
pip install groq scikit-learn pandas reportlab matplotlib
```

### 3. Configure the Groq API Key

Get an API key from:

https://console.groq.com/keys

Set the environment variable:

```python
import os

os.environ["GROQ_API_KEY"] = "your_api_key_here"
```

Alternatively, the notebook securely prompts for the API key using `getpass()`.

**Security:** Never commit API keys, passwords, or other credentials to GitHub.

### 4. Run the Notebook

Open:

```text
RAG_Groq.ipynb
```

You can run it using Google Colab or Jupyter Notebook.

Execute the cells sequentially to:

1. Install dependencies.
2. Configure the Groq API.
3. Load the campus knowledge base.
4. Implement TF-IDF retrieval.
5. Generate answers using both models.
6. Run RAG ON/OFF experiments.
7. Calculate accuracy and response time.
8. Generate the benchmark comparison table.

---

## ⚠️ Limitations

Although the experiment demonstrates the benefits of retrieval-augmented generation, it has several limitations.

- Only five questions were used for evaluation.
- The knowledge base contains synthetic campus information.
- TF-IDF relies on lexical similarity rather than deep semantic understanding.
- The retriever always selects the highest-scoring fact, even if its similarity is low.
- Accuracy is evaluated using predefined regular-expression patterns.
- Response times may vary depending on network conditions and API server load.
- The results are specific to the selected models, prompts, settings, and test questions.

**Research note:** These findings demonstrate performance on a small controlled dataset, not general-purpose RAG accuracy.

---

## 🔮 Future Improvements

Potential improvements for future versions include:

- [ ] Expand the campus knowledge base.
- [ ] Increase the number and diversity of test questions.
- [ ] Implement semantic retrieval using sentence embeddings.
- [ ] Integrate FAISS or ChromaDB for vector search.
- [ ] Add PDF and document ingestion.
- [ ] Implement chunking and metadata filtering.
- [ ] Add source citations to chatbot responses.
- [ ] Introduce a similarity threshold to reject irrelevant retrievals.
- [ ] Compare additional open-weight and commercial LLMs.
- [ ] Evaluate retrieval using Precision@K, Recall@K, and MRR.
- [ ] Evaluate generation using faithfulness and answer relevance.
- [ ] Develop a Streamlit-based interactive chatbot interface.

---

## 🎓 Academic Information

Developed as part of the Natural Language Processing Laboratory course.

| Field | Information |
|---|---|
| University | Green University of Bangladesh |
| Department | Computer Science and Engineering |
| Course | Natural Language Processing |
| Course Code | CSE 414 |
| Semester | Fall 2026 |
| Lab Report | Lab Report 02 |
| Student Name | Md. Rahanul Islam |
| Student ID | 232002089 |
| Section | 232_D2 |

---

## 👨‍💻 Author

**Md. Rahanul Islam**

Computer Science & Engineering Student  
Green University of Bangladesh

<p align="left">
  <a href="https://github.com/reshad89">
    <img src="https://img.shields.io/badge/GitHub-reshad89-181717?style=for-the-badge&logo=github" alt="GitHub">
  </a>
</p>

---

## 📚 References

- [Groq Documentation](https://console.groq.com/docs)
- [Scikit-learn Documentation](https://scikit-learn.org/stable/)
- [TF-IDF Vectorizer](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html)
- [Cosine Similarity](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.pairwise.cosine_similarity.html)

---

<p align="center">

### 🚀 Building More Reliable AI Systems

**Retrieve Relevant Knowledge. Generate Better Answers.**

*Developed with Python, Groq, and Scikit-learn.*

</p>
