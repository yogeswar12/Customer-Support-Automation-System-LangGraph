# Customer Support Assistant main module
# ==========================================================
# CUSTOMER SUPPORT AUTOMATION SYSTEM
# ==========================================================

import os
import sqlite3
from datetime import datetime
from typing import TypedDict, Optional

from langgraph.graph import StateGraph, START, END

from langchain_ollama import ChatOllama
from langchain_ollama import OllamaEmbeddings

from langchain_community.vectorstores import FAISS

from rich.console import Console
from rich.panel import Panel

console = Console()

# ==========================================================
# LLM
# ==========================================================

llm = ChatOllama(
    model="qwen2.5:3b",
    temperature=0
)

# ==========================================================
# EMBEDDINGS
# ==========================================================

embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)

# ==========================================================
# VECTOR DATABASE
# ==========================================================

VECTOR_DB = "support_vector_db"

vector_db = FAISS.load_local(
    VECTOR_DB,
    embeddings,
    allow_dangerous_deserialization=True
)

retriever = vector_db.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 3,
        "fetch_k": 10
    }
)

# ==========================================================
# STATE
# ==========================================================

class SupportState(TypedDict):

    # Customer identity
    customer_name: str
    session_id: str
    query: str
    timestamp: str

    # Conversation
    messages: list
    previous_history: str

    # Classification
    intent: str
    department: str

    # RAG / Agent
    retrieved_context: str
    agent_response: str
    supervisor_response: str

    # Human approval
    approval_required: bool
    approval_status: Optional[bool]
    approval_audit: str

    # Final output
    final_response: str
    error: Optional[str]


# ==========================================================
# SQLITE MEMORY
# ==========================================================

def init_memory():

    with sqlite3.connect("memory.db") as conn:

        conn.execute("""
        CREATE TABLE IF NOT EXISTS conversations(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT,
            customer_name TEXT,
            query TEXT,
            response TEXT,
            department TEXT,
            timestamp TEXT
        )
        """)

    console.print(
        "[green]✓ SQLite memory initialized[/green]"
    )


# ==========================================================
# RAG
# ==========================================================

def retrieve_docs(query: str) -> str:

    docs = retriever.invoke(query)

    chunks = []

    for doc in docs:

        source = doc.metadata.get(
            "source",
            "unknown"
        )

        chunks.append(
            f"[Source: {source}]\n"
            f"{doc.page_content}"
        )

    return "\n\n---\n\n".join(chunks)


# ==========================================================
# MESSAGE HELPER
# ==========================================================

def add_message(
        state,
        role,
        content
):

    state["messages"].append(
        {
            "role": role,
            "content": content
        }
    )
# ==========================================================
# MEMORY READ
# ==========================================================

def memory_read(state: SupportState) -> SupportState:

    try:

        with sqlite3.connect("memory.db") as conn:

            cur = conn.cursor()

            cur.execute("""
                SELECT query, response
                FROM conversations
                WHERE customer_name = ?
                ORDER BY id DESC
                LIMIT 5
            """, (state["customer_name"],))

            rows = cur.fetchall()

        rows.reverse()

        state["previous_history"] = (
            "\n\n".join(
                f"Customer: {q}\nSupport: {r}"
                for q, r in rows
            )
            if rows else ""
        )

    except Exception as e:

        state["error"] = f"Memory read failed: {e}"
        state["previous_history"] = ""

    console.print(
        f"[cyan][MEMORY READ][/cyan] "
        f"{'Found history' if state['previous_history'] else 'No history'}"
    )

    return state


# ==========================================================
# MEMORY WRITE
# ==========================================================

def memory_write(state: SupportState) -> SupportState:

    try:

        state["timestamp"] = datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        )

        with sqlite3.connect("memory.db") as conn:

            conn.execute("""
                INSERT INTO conversations(
                    session_id,
                    customer_name,
                    query,
                    response,
                    department,
                    timestamp
                )
                VALUES (?, ?, ?, ?, ?, ?)
            """, (

                state.get("session_id", ""),

                state.get(
                    "customer_name",
                    "anonymous"
                ),

                state.get("query", ""),

                state.get(
                    "final_response",
                    ""
                ),

                state.get(
                    "department",
                    "memory_recall"
                ),

                state.get(
                    "timestamp",
                    ""
                )
            ))

        console.print(
            "[green][MEMORY WRITE][/green] "
            "Conversation saved"
        )

    except Exception as e:

        state["error"] = (
            f"Memory write failed: {e}"
        )

        console.print(
            f"[red][MEMORY WRITE][/red] "
            f"{e}"
        )

    return state


# ==========================================================
# INTENT CLASSIFIER
# ==========================================================

VALID_INTENTS = {

    "sales",

    "technical",

    "billing",

    "account",

    "memory",

    "refund_request",

    "subscription_cancellation",

    "account_closure",

    "compensation_request",

    "escalation"
}


def intent_classifier(
        state: SupportState
) -> SupportState:

    query = state["query"]
    query_lower = query.lower()

    # ======================================================
    # RULE-BASED HIGH PRIORITY INTENTS
    # ======================================================

    if (
        "previous" in query_lower
        or "history" in query_lower
        or "past issue" in query_lower
    ):

        state["intent"] = "memory"

        console.print(
            "[yellow][INTENT][/yellow] memory"
        )

        return state

    if "refund" in query_lower:

        state["intent"] = "refund_request"

        console.print(
            "[yellow][INTENT][/yellow] refund_request"
        )

        return state

    if (
        "cancel subscription" in query_lower
        or "cancel my subscription" in query_lower
        or "subscription cancellation" in query_lower
    ):

        state["intent"] = (
            "subscription_cancellation"
        )

        console.print(
            "[yellow][INTENT][/yellow] "
            "subscription_cancellation"
        )

        return state

    if (
        "close account" in query_lower
        or "account closure" in query_lower
        or "delete account" in query_lower
    ):

        state["intent"] = "account_closure"

        console.print(
            "[yellow][INTENT][/yellow] "
            "account_closure"
        )

        return state

    if "compensation" in query_lower:

        state["intent"] = (
            "compensation_request"
        )

        console.print(
            "[yellow][INTENT][/yellow] "
            "compensation_request"
        )

        return state

    if (
        "manager" in query_lower
        or "escalate" in query_lower
        or "management" in query_lower
    ):

        state["intent"] = "escalation"

        console.print(
            "[yellow][INTENT][/yellow] escalation"
        )

        return state

    # ======================================================
    # LLM CLASSIFICATION
    # ======================================================

    prompt = f"""
You are a customer support intent classifier.

Classify the customer query into
exactly one category:

sales
technical
billing
account
memory

Examples:

"What are your pricing plans?"
-> sales

"My app crashes"
-> technical

"I forgot my password"
-> account

"I need an invoice"
-> billing

"What was my previous issue?"
-> memory

Customer Query:
"{query}"

Return ONLY the category.
"""

    try:

        raw = (
            llm
            .invoke(prompt)
            .content
            .strip()
            .lower()
        )

        intent = (
            raw.split()[0]
            if raw.split()
            else "technical"
        )

        if intent not in {
            "sales",
            "technical",
            "billing",
            "account",
            "memory"
        }:
            intent = "technical"

        state["intent"] = intent

        console.print(
            f"[yellow][INTENT][/yellow] "
            f"{intent}"
        )

    except Exception as e:

        state["error"] = (
            f"Intent classification failed: {e}"
        )

        state["intent"] = "technical"

    return state

# ==========================================================
# ROUTERS
# ==========================================================

INTENT_TO_DEPARTMENT = {

    "sales": "sales",

    "technical": "technical",

    "billing": "billing",

    "account": "account",

    "memory": None,

    "refund_request": "billing",

    "subscription_cancellation": "billing",

    "account_closure": "account",

    "compensation_request": "billing",

    "escalation": "billing"
}

def route_department(
        state: SupportState
):

    intent = state["intent"]

    # memory recall bypasses agents
    if intent == "memory":

        console.print(
            "[blue][ROUTER][/blue] "
            "memory -> supervisor"
        )

        return "supervisor"

    department = (
        INTENT_TO_DEPARTMENT
        .get(
            intent,
            "technical"
        )
    )

    state["department"] = department

    console.print(
        f"[blue][ROUTER][/blue] "
        f"{intent} -> "
        f"{department}_agent"
    )

    return f"{department}_agent"


# ==========================================================
# APPROVAL CHECK
# ==========================================================

HIGH_RISK_INTENTS = {

    "refund_request",

    "subscription_cancellation",

    "account_closure",

    "compensation_request",

    "escalation"
}


def approval_check(
        state: SupportState
) -> SupportState:

    state["approval_required"] = (
        state["intent"]
        in HIGH_RISK_INTENTS
    )

    if not state["approval_required"]:

        state["approval_audit"] = (
            "No approval required."
        )

        state["approval_status"] = None

    console.print(
        f"[magenta]"
        f"[APPROVAL]"
        f" {state['approval_required']}"
        f"[/magenta]"
    )

    return state


def route_approval(
        state: SupportState
):

    if state["approval_required"]:

        return "human_approval"

    return "supervisor"


def route_post_approval(
        state: SupportState
):

    if state["approval_status"] is True:

        return "supervisor"

    if state["approval_status"] is False:

        return "supervisor"

    return "supervisor"

#this is part 2 end

# ==========================================================
# SALES AGENT
# ==========================================================

def sales_agent(state: SupportState) -> SupportState:

    try:

        context = retrieve_docs(state["query"])
        state["retrieved_context"] = context

        prompt = f"""
You are a Sales Support Agent.

Previous customer history:
{state["previous_history"] or "No previous history."}

Customer query:
{state["query"]}

Retrieved information:
{context}

Provide a professional response.
"""

        response = llm.invoke(prompt).content

        state["agent_response"] = response

        add_message(
            state,
            "user",
            state["query"]
        )

        add_message(
            state,
            "assistant",
            response
        )

    except Exception as e:

        state["error"] = f"Sales agent failed: {e}"
        state["agent_response"] = (
            "Unable to process sales request."
        )

    return state


# ==========================================================
# TECHNICAL AGENT
# ==========================================================

def technical_agent(state: SupportState) -> SupportState:

    try:

        context = retrieve_docs(state["query"])
        state["retrieved_context"] = context

        prompt = f"""
You are a Technical Support Agent.

Previous customer history:
{state["previous_history"] or "No previous history."}

Customer query:
{state["query"]}

Technical documentation:
{context}

Provide troubleshooting assistance.
"""

        response = llm.invoke(prompt).content

        state["agent_response"] = response

        add_message(state, "user", state["query"])
        add_message(state, "assistant", response)

    except Exception as e:

        state["error"] = f"Technical agent failed: {e}"
        state["agent_response"] = (
            "Unable to process technical request."
        )

    return state


# ==========================================================
# BILLING AGENT
# ==========================================================

def billing_agent(state: SupportState) -> SupportState:

    try:

        context = retrieve_docs(state["query"])
        state["retrieved_context"] = context

        prompt = f"""
You are a Billing Support Agent.

Previous customer history:
{state["previous_history"] or "No previous history."}

Customer query:
{state["query"]}

Billing documents:
{context}

Provide billing assistance.
"""

        response = llm.invoke(prompt).content

        state["agent_response"] = response

        add_message(state, "user", state["query"])
        add_message(state, "assistant", response)

    except Exception as e:

        state["error"] = f"Billing agent failed: {e}"
        state["agent_response"] = (
            "Unable to process billing request."
        )

    return state


# ==========================================================
# ACCOUNT AGENT
# ==========================================================

def account_agent(state: SupportState) -> SupportState:

    try:

        context = retrieve_docs(state["query"])
        state["retrieved_context"] = context

        prompt = f"""
You are an Account Support Agent.

Previous customer history:
{state["previous_history"] or "No previous history."}

Customer query:
{state["query"]}

Account information:
{context}

Provide account assistance.
"""

        response = llm.invoke(prompt).content

        state["agent_response"] = response

        add_message(state, "user", state["query"])
        add_message(state, "assistant", response)

    except Exception as e:

        state["error"] = f"Account agent failed: {e}"
        state["agent_response"] = (
            "Unable to process account request."
        )

    return state


# ==========================================================
# HUMAN APPROVAL
# ==========================================================

def human_approval(
        state: SupportState
) -> SupportState:

    print("\n" + "="*40)
    print("HUMAN APPROVAL REQUIRED")
    print("="*40)

    print(
        f"Customer : "
        f"{state['customer_name']}"
    )

    print(
        f"Intent   : "
        f"{state['intent']}"
    )

    print(
        f"Query    : "
        f"{state['query']}"
    )

    print(
        f"Response : "
        f"{state['agent_response']}"
    )

    while True:

        decision = input(
            "\nApprove? (y/n): "
        ).strip().lower()

        if decision in ("y", "n"):
            break

        print(
            "Please enter y or n"
        )

    approved = decision == "y"

    state["approval_status"] = approved

    state["approval_audit"] = (
        f"Approval Required : True\n"
        f"Customer          : "
        f"{state['customer_name']}\n"
        f"Intent            : "
        f"{state['intent']}\n"
        f"Human Decision    : "
        f"{'Approved' if approved else 'Rejected'}\n"
        f"Reviewer          : "
        f"Human Supervisor\n"
        f"Timestamp         : "
        f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
    )

    return state


# ==========================================================
# SUPERVISOR
# ==========================================================

def supervisor(
        state: SupportState
) -> SupportState:

    # never override rejection
    if state.get(
        "approval_status"
    ) is False:

        rejection = (
            "After review by our "
            "supervisor team, "
            "your request could "
            "not be approved."
        )

        state["supervisor_response"] = rejection
        state["final_response"] = rejection

        return state

    previous_history = (
        state.get(
            "previous_history"
        )
        or
        "No previous history."
    )

    retrieved_context = (
        state.get(
            "retrieved_context"
        )
        or
        "No documents retrieved."
    )

    agent_response = (
        state.get(
            "agent_response"
        )
        or
        "No agent response."
    )

    approval_audit = (
        state.get(
            "approval_audit"
        )
        or
        "No approval required."
    )

    approval_status = (
        "Approved"
        if state.get(
            "approval_status"
        ) is True
        else
        "Not required"
    )

    formatted_messages = "\n".join(
        f"{m['role'].capitalize()}: "
        f"{m['content']}"
        for m in
        state.get(
            "messages",
            []
        )
    )

    prompt = f"""
You are the Customer Support
Supervisor at ABC Technologies.

Customer Query:
{state['query']}

Previous History:
{previous_history}

Retrieved Context:
{retrieved_context}

Agent Response:
{agent_response}

Approval Status:
{approval_status}

Approval Audit:
{approval_audit}

Conversation:
{formatted_messages}

Tasks:
1. Verify facts.
2. Verify policy.
3. Improve response.
4. Generate final answer.

Return only the final response.
"""

    try:

        response = (
            llm
            .invoke(prompt)
            .content
        )

        state["supervisor_response"] = response
        state["final_response"] = response

        console.print(
            "[green]"
            "[SUPERVISOR]"
            " Final response generated"
            "[/green]"
        )

    except Exception as e:

        state["error"] = (
            f"Supervisor failed: {e}"
        )

        fallback = (
            state.get(
                "agent_response",
                "System error."
            )
        )

        state["supervisor_response"] = fallback
        state["final_response"] = fallback

    return state

# ==========================================================
# GRAPH
# ==========================================================

builder = StateGraph(SupportState)

# Nodes
builder.add_node("memory_read", memory_read)

builder.add_node(
    "intent_classifier",
    intent_classifier
)

builder.add_node(
    "sales_agent",
    sales_agent
)

builder.add_node(
    "technical_agent",
    technical_agent
)

builder.add_node(
    "billing_agent",
    billing_agent
)

builder.add_node(
    "account_agent",
    account_agent
)

builder.add_node(
    "approval_check",
    approval_check
)

builder.add_node(
    "human_approval",
    human_approval
)

builder.add_node(
    "supervisor",
    supervisor
)

builder.add_node(
    "memory_write",
    memory_write
)

# ==========================================================
# EDGES
# ==========================================================

builder.add_edge(
    START,
    "memory_read"
)

builder.add_edge(
    "memory_read",
    "intent_classifier"
)

# department routing
builder.add_conditional_edges(
    "intent_classifier",
    route_department,
    {
        "sales_agent":
            "sales_agent",

        "technical_agent":
            "technical_agent",

        "billing_agent":
            "billing_agent",

        "account_agent":
            "account_agent",

        "supervisor":
            "supervisor"
    }
)

# all agents
builder.add_edge(
    "sales_agent",
    "approval_check"
)

builder.add_edge(
    "technical_agent",
    "approval_check"
)

builder.add_edge(
    "billing_agent",
    "approval_check"
)

builder.add_edge(
    "account_agent",
    "approval_check"
)

# approval routing
builder.add_conditional_edges(
    "approval_check",
    route_approval,
    {
        "human_approval":
            "human_approval",

        "supervisor":
            "supervisor"
    }
)

builder.add_conditional_edges(
    "human_approval",
    route_post_approval,
    {
        "supervisor":
            "supervisor"
    }
)

builder.add_edge(
    "supervisor",
    "memory_write"
)

builder.add_edge(
    "memory_write",
    END
)

graph = builder.compile()


# ==========================================================
# DEMO
# ==========================================================

demo_queries = [

    (
        "David",
        "What are the pricing plans available for your software?"
    ),

    (
        "David",
        "I forgot my account password."
    ),

    (
        "David",
        "My application crashes whenever I upload a file."
    ),

    (
        "David",
        "I need a refund for my annual subscription."
    ),

    (
        "David",
        "What was my previous support issue?"
    ),
]


# ==========================================================
# MAIN
# ==========================================================

if __name__ == "__main__":

    init_memory()

    for customer, query in demo_queries:

        console.rule()

        console.print(
            Panel(
                query,
                title=f"Customer: {customer}"
            )
        )

        state = {

            "customer_name": customer,

            "session_id":
                "demo_session",

            "query":
                query,

            "timestamp":
                "",

            "messages":
                [],

            "previous_history":
                "",

            "intent":
                "",

            "department":
                "",

            "retrieved_context":
                "",

            "agent_response":
                "",

            "supervisor_response":
                "",

            "approval_required":
                False,

            "approval_status":
                None,

            "approval_audit":
                "",

            "final_response":
                "",

            "error":
                None
        }

        result = graph.invoke(
            state
        )

        console.print(
            Panel(
                result[
                    "final_response"
                ],
                title="FINAL RESPONSE"
            )
        )

        if result["error"]:

            console.print(
                f"[red]"
                f"{result['error']}"
                f"[/red]"
            )