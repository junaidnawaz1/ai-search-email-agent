import os
import json
import re
from dotenv import load_dotenv
import streamlit as st
from serpapi import GoogleSearch
from langchain_groq import ChatGroq
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver
import yagmail
from pymongo import MongoClient


# Load environment variables from the .env file
load_dotenv()

# ===== Silent initialization (no Streamlit commands yet) =====
issues = []  # (message, is_error) — displayed after set_page_config

# API Keys — sanitize by stripping whitespace and any surrounding quotes
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if GROQ_API_KEY:
    GROQ_API_KEY = GROQ_API_KEY.strip().strip("\"'")
    if not GROQ_API_KEY:
        issues.append(("GROQ_API_KEY is empty after sanitization. Check your .env file.", True))
else:
    issues.append(("GROQ_API_KEY not found! Check your .env file.", True))

SERP_API_KEY = os.getenv("SERP_API_KEY")
if SERP_API_KEY:
    SERP_API_KEY = SERP_API_KEY.strip().strip("\"'")
    if not SERP_API_KEY:
        issues.append(("SERP_API_KEY is empty after sanitization. Check your .env file.", True))
else:
    issues.append(("SERP_API_KEY not found! Check your .env file.", True))

# MongoDB Connection with Error Handling
MONGODB_URI = os.getenv("MONGODB_URI")
client = None
db = None
searches_collection = None
conversations_collection = None

if MONGODB_URI:
    try:
        client = MongoClient(MONGODB_URI, serverSelectionTimeoutMS=5000)
        # Test the connection
        client.admin.command('ping')
        db = client["ai_agent"]
        searches_collection = db["searches"]
        conversations_collection = db["conversations"]
    except Exception as e:
        issues.append((f"MongoDB connection failed: {e}. The app will continue without database features.", False))
else:
    issues.append(("MONGODB_URI not set in .env file. The app will continue without database features.", False))

# Email Setup
EMAIL_USER = os.getenv("EMAIL_USER")
EMAIL_PASS = os.getenv("EMAIL_PASS")
yag = None

if EMAIL_USER and EMAIL_PASS:
    try:
        yag = yagmail.SMTP(EMAIL_USER, EMAIL_PASS)
    except Exception as e:
        issues.append((f"Email setup failed: {e}. Email sending will not be available.", False))
else:
    issues.append(("EMAIL_USER and/or EMAIL_PASS not set in .env file. Email sending will not be available.", False))


def send_email_tool(recipient: str, subject: str, content: str) -> str:
    """Sends an email to recipient, with subject and body."""
    if yag is None:
        return "Error: Email service is not configured. Please set EMAIL_USER and EMAIL_PASS in your .env file."
    try:
        yag.send(
            to=recipient,
            subject=subject,
            contents=content
        )
        return f"Email sent to {recipient} with subject '{subject}'"
    except Exception as e:
        return f"Failed to send email: {str(e)}"


class MissingRecipientError(Exception):
    """Raised when no recipient email can be extracted from a natural language command."""
    pass


def parse_nl_email_command(nl_command: str, api_key: str) -> dict:
    """Parse a natural language email command using Groq LLM.

    Returns a dict with keys: recipient, subject, body.
    Raises MissingRecipientError if no recipient found.
    Raises Exception for other errors.
    """
    if not api_key:
        raise Exception("Groq API key is not configured. Please set GROQ_API_KEY in your .env file.")

    llm = ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0.3,
        api_key=api_key
    )

    prompt = f"""You are an intelligent email assistant. Parse the following user request and compose a professional email.

User request: "{nl_command}"

Extract or compose the following:
1. "recipient": The recipient's email address. If no email address is mentioned, use null.
2. "subject": A concise, professional subject line that summarizes the email.
3. "body": A professional, complete email body. If the user says something like "tell him/her/them [message]", write a proper email around that message. Use appropriate salutation (Dear [Name], Hello, etc.) and closing (Best regards, Sincerely, etc.). Make it sound natural and professional.

Return ONLY valid JSON in this exact format — no other text:
{{"recipient": "email or null", "subject": "subject line", "body": "full email body"}}"""

    response = llm.invoke([{"role": "user", "content": prompt}])
    content = response.content.strip()

    # Extract JSON from the response (in case the LLM adds extra text)
    json_match = re.search(r'\{.*\}', content, re.DOTALL)
    if json_match:
        content = json_match.group(0)

    parsed = json.loads(content)
    recipient = parsed.get("recipient", "").strip()
    subject = parsed.get("subject", "").strip()
    body = parsed.get("body", "").strip()

    # Check if recipient is missing or invalid
    if not recipient or recipient.lower() == "null" or "@" not in recipient:
        raise MissingRecipientError(
            "Could not find a recipient email address in your request. "
            "Please provide the recipient's email address."
        )

    if not subject:
        subject = "No Subject"
    if not body:
        body = "No content provided."

    return {"recipient": recipient, "subject": subject, "body": body}


# ===== Streamlit Page Config (MUST be first Streamlit command) =====
st.set_page_config(page_title="AI Search & Email Agent", layout="wide")

# Display all collected warnings/errors
for msg, is_error in issues:
    if is_error:
        st.error(msg)
    else:
        st.warning(msg)


st.markdown("""
<style>
.hero-section {
    text-align: center;
    padding: 2rem 0;
}
.hero-title {
    font-size: 2.5rem;
    font-weight: 700;
    margin-bottom: 0.5rem;
}
.hero-subtitle {
    font-size: 1.2rem;
    color: #666;
}
.results-container {
    padding: 1rem;
    background-color: #f0f2f6;
    border-radius: 10px;
    margin-top: 1rem;
}
.email-form {
    padding: 1rem;
}
.stForm {
    border: 1px solid #e0e0e0;
    border-radius: 8px;
    padding: 1.5rem;
}
</style>
""", unsafe_allow_html=True)

# ===== Groq Model Initialization with Error Handling =====
model = None
groq_init_error = False

if GROQ_API_KEY:
    try:
        model = ChatGroq(
            model="llama-3.3-70b-versatile",
            temperature=0.0,
            max_retries=2,
            api_key=GROQ_API_KEY
        )
    except Exception as e:
        groq_init_error = True
        st.error(f"❌ Groq API initialization failed: {e}. Please check your GROQ_API_KEY in .env.")
else:
    st.error("❌ GROQ_API_KEY is missing. The AI Search Agent will not function.")

memory = InMemorySaver()
Checkpointer = memory


if "conversation_history" not in st.session_state:
    st.session_state.conversation_history = []

if "search_triggered" not in st.session_state:
    st.session_state.search_triggered = False


def serpapi_search(query: str):
    """Searches for a query using SerpAPI"""
    params = {
        "q": query,
        "hl": "en",
        "gl": "us",
        "api_key": SERP_API_KEY
    }
    search = GoogleSearch(params)
    results = search.get_dict()

    if "organic_results" in results:
        return [
            {"title": r["title"], "link": r["link"],
                "snippet": r.get("snippet", "")}
            for r in results["organic_results"][:5]
        ]
    return {"error": "No results found"}


def on_search_input():
    st.session_state.search_triggered = True


# Only create the agent if model was initialized successfully
agent = None
if model:
    agent = create_agent(
        model=model,
        tools=[serpapi_search, send_email_tool],
        system_prompt="""You are an intelligent AI Search & Email Agent designed to help users find information and take actions.

IMPORTANT: Remember and acknowledge user information:
- Refer back to previous messages in this conversation to recall user details
- Be friendly and personable by using the user's name when appropriate

Your capabilities:
1. Search the internet using serpapi_search tool - use this to find current, accurate information on any topic
2. Send emails using send_email_tool - use this when the user asks you to send an email. You must provide:
   - recipient: the email address to send to
   - subject: a clear, concise subject line
   - content: the email body

When the user asks you to send an email, compose a professional, polite email body automatically based on their request. Extract the recipient's email from their message.

Give long explanations on your topic of discussion and then ask the user if they want to search or send an email.
""",
        checkpointer=Checkpointer
    )

# ===== Tabs =====
tab1, tab2 = st.tabs(["🔍 Search Agent", "📧 Email Agent"])

# ===== Tab 1: Search Agent =====
with tab1:
    st.markdown("""
        <div class="hero-section">
            <div class="hero-title">🔍 AI Search Agent</div>
            <div class="hero-subtitle">Powered by Groq & SerpAPI</div>
        </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns([4, 1], gap="small")

    with col1:
        user_query = st.text_input(
            "Search the internet:",
            placeholder="What do you want to search for?",
            label_visibility="collapsed",
            on_change=on_search_input,
            key="user_query_input"
        )

    with col2:
        search_button = st.button("🔍 Search", use_container_width=True)

    if search_button or st.session_state.search_triggered:
        st.session_state.search_triggered = False
        if user_query.strip():
            st.session_state.conversation_history.append({
                "role": "user",
                "content": user_query
            })

            if agent is None:
                st.error("❌ The AI agent is not available. Check your GROQ_API_KEY in .env and restart the app.")
            else:
                with st.spinner("🔄 Searching..."):
                    try:
                        response = agent.invoke(
                            {"messages": st.session_state.conversation_history},
                            config={"configurable": {"thread_id": "1234567"}}
                        )
                        result = response["messages"][-1].content

                        st.session_state.conversation_history.append({
                            "role": "assistant",
                            "content": result
                        })

                        st.success("✅ Search completed!")
                        st.markdown('<div class="results-container">', unsafe_allow_html=True)
                        st.markdown("### 📊 Results:")
                        st.write(result)
                        st.markdown('</div>', unsafe_allow_html=True)
                    except Exception as e:
                        error_msg = str(e)
                        if "401" in error_msg or "Unauthorized" in error_msg or "Invalid API Key" in error_msg:
                            st.error("❌ Groq API authentication failed (401). Your GROQ_API_KEY may be invalid or expired. Please check your .env file and ensure the key is correct (no extra spaces or quotes).")
                        else:
                            st.error(f"❌ Search failed: {error_msg}")
        else:
            st.warning("Please enter a search query")

# ===== Tab 2: Email Agent =====
with tab2:
    st.markdown("""
        <div class="hero-section">
            <div class="hero-title">📧 Email Agent</div>
            <div class="hero-subtitle">Send emails — manually or with natural language</div>
        </div>
    """, unsafe_allow_html=True)

    # Email service status
    if yag is None:
        st.info("ℹ️ Email service is not configured. To enable email sending, add EMAIL_USER and EMAIL_PASS to your .env file.")
    else:
        st.success(f"✅ Email service is configured and ready (sending as {EMAIL_USER}).")

    # ===== Natural Language Email Section =====
    st.markdown("### 🤖 Natural Language Email")
    st.caption("Describe the email you want to send in plain English — the AI will compose it for you")

    nl_command = st.text_area(
        "What email would you like to send?",
        placeholder='e.g. send email to junaidnawaz017786@gmail.com telling him I cannot come to school due to illness',
        height=100,
        key="nl_email_input"
    )

    nl_send_clicked = st.button("🤖 Compose & Send", use_container_width=True, key="nl_send_btn")

    if nl_send_clicked:
        if not nl_command.strip():
            st.warning("Please describe the email you want to send.")
        elif yag is None:
            st.error("❌ Email service is not configured. Please set EMAIL_USER and EMAIL_PASS in your .env file and restart the app.")
        elif not GROQ_API_KEY:
            st.error("❌ Groq API key is not configured. Natural language email composition requires GROQ_API_KEY in your .env file.")
        else:
            with st.spinner("🧠 Analyzing your request and composing a professional email..."):
                try:
                    parsed = parse_nl_email_command(nl_command.strip(), GROQ_API_KEY)

                    # Show the composed email for confirmation
                    with st.expander("📄 Review composed email", expanded=True):
                        st.markdown(f"**To:** {parsed['recipient']}")
                        st.markdown(f"**Subject:** {parsed['subject']}")
                        st.markdown("---")
                        st.markdown(parsed['body'])

                    # Send the email
                    with st.spinner("📨 Sending email..."):
                        send_result = send_email_tool(parsed["recipient"], parsed["subject"], parsed["body"])
                        if "sent" in send_result.lower():
                            st.success(f"✅ {send_result}")
                        else:
                            st.error(f"❌ {send_result}")

                except MissingRecipientError as e:
                    st.warning(f"⚠️ {e}")
                except json.JSONDecodeError:
                    st.error("❌ Failed to understand your request. Please try rephrasing it.")
                except Exception as e:
                    st.error(f"❌ {str(e)}")

    st.markdown("---")

    # ===== Manual Compose Section (existing) =====
    st.markdown("### ✏️ Manual Compose")
    st.caption("Fill in the fields manually to send an email")

    with st.form("email_form", clear_on_submit=True):
        recipient = st.text_input(
            "Recipient Email *",
            placeholder="recipient@example.com"
        )
        subject = st.text_input(
            "Subject *",
            placeholder="Email subject"
        )
        body = st.text_area(
            "Message Body *",
            placeholder="Type your message here...",
            height=200
        )

        send_clicked = st.form_submit_button("📧 Send Email", use_container_width=True)

    if send_clicked:
        if not recipient or not subject or not body:
            st.warning("Please fill in all fields (recipient, subject, and message body).")
        elif yag is None:
            st.error("❌ Email service is not configured. Please set EMAIL_USER and EMAIL_PASS in your .env file and restart the app.")
        else:
            with st.spinner("📨 Sending email..."):
                result = send_email_tool(recipient, subject, body)
                if "sent" in result.lower():
                    st.success(f"✅ {result}")
                else:
                    st.error(f"❌ {result}")
