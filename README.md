# ML_agent
# ML_agent

An intelligent ML-driven agent for user behavior analysis and customer segmentation using clustering techniques and LLM-powered reasoning.

## Overview

This project analyzes user behavioral data and generates meaningful customer segments for business insights and targeted decision-making. It combines machine learning, clustering methods, feature engineering, and LLM-based contextual reasoning.

### Key Features

- User behavior preprocessing and feature engineering
- Customer segmentation using clustering algorithms
- HDBSCAN-based grouping of similar users
- Macro-level feature generation
- LLM-assisted business context understanding
- Automated filtering and analysis pipeline
- Support for structured datasets (.csv)

---

## Project Structure

```bash
ML_agent/
│
├── models/                       # Model inputs and generated features
├── hdbscan_clustering.py         # Main clustering and analysis pipeline
├── user_filtering_agent.py       # User filtering logic
├── k-prototypes.py               # Mixed-data clustering
├── com.py                        # Utility/helper functions
├── nb_test.py                    # Testing scripts
├── clustering_v2.ipynb           # Experiment notebook
├── *.csv                         # User behavior datasets
├── .gitignore
└── README.md
```

---

## Tech Stack

**Languages & Libraries**

- Python
- Pandas
- NumPy
- Scikit-learn
- HDBSCAN
- LangChain
- OpenAI API
- Jupyter Notebook

---

## Installation

Clone the repository:

```bash
git clone git@github.com:ruhiigupta/ML_agent.git

cd ML_agent
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate environment:

Windows:

```bash
.venv\Scripts\activate
```

Mac/Linux:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Environment Variables

Create a `.env` file in the project root:

```env
OPENAI_API_KEY=your_api_key_here
```

Never upload your `.env` file.

---

## Usage

Run the main clustering pipeline:

```bash
python hdbscan_clustering.py
```

Run filtering agent:

```bash
python user_filtering_agent.py
```

---

## Workflow

1. Load user behavior data
2. Preprocess and clean data
3. Generate features
4. Apply clustering techniques
5. Segment users
6. Use LLM reasoning for business insights
7. Generate recommendations

---

## Sample Use Case

Business query:

> "Segment customers based on engagement and value for targeted marketing campaigns"

Output:

- High-value active users
- Casual users
- At-risk users
- Low-engagement users

---

## Future Improvements

- Interactive dashboard
- Real-time data ingestion
- RAG integration
- Improved recommendation engine
- Deployment with FastAPI

---

## Author

Ruhi Gupta
IIT Roorkee