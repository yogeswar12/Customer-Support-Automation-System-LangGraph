# Customer Support Automation System using LangGraph

## Project Overview

This project implements an AI-Powered Customer Support Automation System for ABC Technologies using LangGraph, LangChain, Ollama, FAISS, and SQLite.

The system automates customer support operations by classifying customer queries, routing them to specialized departments, retrieving relevant information using RAG, maintaining conversation history, performing human-in-the-loop approvals, and generating validated responses through a supervisor agent.

---

## Features

* Intent Classification
* Conditional Routing
* Sales Support Agent
* Technical Support Agent
* Billing Support Agent
* Account Support Agent
* Retrieval Augmented Generation (RAG)
* SQLite Conversation Memory
* Human-in-the-Loop Approval Workflow
* Supervisor Validation Agent
* Final Response Generation

---

## Technologies Used

* Python
* LangGraph
* LangChain
* Ollama
* FAISS
* SQLite
* Rich Library

---

## Project Structure

```
Customer_Support_Assistant/
│
├── customer_support.py
├── create_vector_db.py
├── README.md
├── memory.db
│
├── documents/
│   ├── company_policy.txt
│   ├── pricing_guide.txt
│   ├── technical_manual.txt
│   └── faq.txt
│
└── support_vector_db/
    ├── index.faiss
    └── index.pkl
```

---

## Installation

Install the required dependencies:

```bash
pip install -r requirements.txt
```

---

## Running the Project

Create the vector database:

```bash
python create_vector_db.py
```

Run the customer support system:

```bash
python customer_support.py
```

---

## Workflow

START

↓

Memory Read

↓

Intent Classification

↓

Conditional Routing

↓

Sales / Technical / Billing / Account Agent

↓

Approval Check

↓

Human Approval (if required)

↓

Supervisor Validation

↓

Memory Write

↓

END

---



---

## Author

D Yogeshwar Reddy


