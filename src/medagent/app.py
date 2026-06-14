import difflib
from langchain_core.messages import HumanMessage
from langchain_ollama import ChatOllama
from langgraph.prebuilt import create_react_agent
from langchain_core.tools import tool
import requests
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
from bs4 import BeautifulSoup
import zipfile
from io import BytesIO
import numpy as np
import gradio as gr
import json
from datetime import datetime
from langchain_text_splitters import RecursiveCharacterTextSplitter

#######################################################################################################################
######################################### Prerequisites ###############################################################
#######################################################################################################################

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=20,
    length_function=len,
    is_separator_regex=False,
)

embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
llm = ChatOllama(model="granite4.1:8b", temperature=0)

df_spl = pd.read_csv('full_spl.csv')
ibuprofen_365 = df_spl[df_spl['title'].str.contains('365 WHOLE FOODS MARKET IBUPROFEN', case=False, na=False)]
naproxen = df_spl[df_spl['title'].str.contains('AMAZON BASIC CARE NAPROXEN SODIUM', case=False, na=False)]
sertraline_tablet = df_spl[df_spl['title'].str.contains('ZOLOFT (SERTRALINE HYDROCHLORIDE) TABLET, FILM COATED ZOLOFT '
                                                        '(SERTRALINE HYDROCHLORIDE) SOLUTION, CONCENTRATE '
                                                        '[ROERIG]', regex=False)]
sertraline_powder = df_spl[df_spl['title'].str.contains('SERTRALINE HCL powder', case=False, na=False)]
lisinopril = df_spl[df_spl['title'].str.contains('LISINOPRIL AND HYDROCHLOROTHIAZIDE (LISINOPRIL AND '
                                                 'HYDROCHLOROTHIAZIDE TABLETS) TABLET [PREFERRED PHARMACEUTICALS INC.]'
                                                 , regex=False)].iloc[1].to_frame().T
metformin = df_spl[df_spl['title'].str.contains('APPFORMIN-D', case=False, na=False)]


def _fetch_spl_section(setid: str, version: str, section: str) -> str | None:
    url = (
        "https://dailymed.nlm.nih.gov/dailymed/getFile.cfm"
        f"?type=zip&setid={setid}&version={version}"
    )
    r = requests.get(url)
    with zipfile.ZipFile(BytesIO(r.content)) as z:
        xml_file = next((n for n in z.namelist() if n.endswith(".xml")), None)
        if not xml_file:
            return None
        xml_content = z.read(xml_file)

    soup = BeautifulSoup(xml_content, "xml")

    titles = []
    contents = []

    for sec in soup.find_all("section"):
        title_tag = sec.find("title")
        if not title_tag:
            continue

        title = title_tag.get_text(strip=True)
        text = sec.get_text(" ", strip=True)

        if title and text:
            titles.append(title)
            contents.append(text)

    if not titles:
        return None

    best_idx = _get_relevant_section(section, titles)
    return contents[best_idx]


def _get_relevant_section(section, titles):
    ## Performs semantic search on sections names
    query_vec = embedding_model.encode([section])[0]
    title_vecs = embedding_model.encode(titles)
    scores = cosine_similarity([query_vec], title_vecs)[0]
    ### Returns relevant section id
    return int(np.argmax(scores))


def _get_relevant_paragraph_chunks(query, texts):
    ## Performs semantic search on section paragraphs
    query_vec = embedding_model.encode([query])[0]
    texts_vecs = embedding_model.encode(texts)
    scores = cosine_similarity([query_vec], texts_vecs)[0]
    ### Returns top 3 chunks id
    return np.argsort(scores)[::-1][:3]


#######################################################################################################################
######################################### Tools #######################################################################
#######################################################################################################################

@tool
def get_drug_section(setid: str, query: str, section: str = 'warnings'):
    # DocStrings are needed for llm to choose what tools are appropriate
    """
    Get a particular section from a drug SPL.

    Args:
        setid: SPL set ID.
        query: What the user is wanting to know.
        section: Section title to search for (e.g. "warnings",
            "indications and usage", "adverse reactions", "purpose").
    """
    url = f"https://dailymed.nlm.nih.gov/dailymed/services/v2/spls/{setid}.xml"
    r = requests.get(url)

    soup = BeautifulSoup(r.content, "xml")

    titles = []
    contents = []

    for sec in soup.find_all("section"):
        title_tag = sec.find("title")
        if not title_tag:
            continue

        title = title_tag.get_text(strip=True)
        text = sec.get_text(" ", strip=True)

        if title and text:
            titles.append(title)
            contents.append(text)

    if not titles:
        return ""

    # --- embedding functions ---

    best_idx = _get_relevant_section(section, titles)
    content = contents[best_idx]
    texts = text_splitter.split_text(content)
    top_three_indices = _get_relevant_paragraph_chunks(query, texts)
    top_three_chunks = [texts[i] for i in top_three_indices]
    return json.dumps(top_three_chunks)


@tool
def get_drug_history(setid: str, reference_month: int, reference_year: int,
                     section: str):
    """
    Get SPL changes before the reference date and the most up-to-date.

    Args:
        setid: SPL set ID.
        reference_month: Reference month (1–12)
        reference_year: Reference year (e.g. 2023)
        section (str): Section title to search for (e.g. "warnings",
        "indications and usage", "adverse reactions", "purpose").
    """
    URL = f"https://dailymed.nlm.nih.gov/dailymed/services/v2/spls/{setid}/history.json"
    r = requests.get(url=URL)
    data = r.json()['data']['history']

    reference_date = datetime(reference_year, reference_month, 1)
    before_version = 0
    latest_version = 0

    for item in data:
        pub_date = datetime.strptime(item['published_date'], '%b %d, %Y')
        if pub_date < reference_date:
            before_version = item['spl_version']
    latest_version = data[0]['spl_version']
    if latest_version == 1:  ## the first SPL version is always set 1 which means it was never updated
        return f"No update since {reference_month}/{reference_year}"
    else:
        old = _fetch_spl_section(setid, before_version, section)
        new = _fetch_spl_section(setid, latest_version, section)
        if old == new:
            return f"'{section}' has not changed between version {before_version} and {latest_version}."
        diff = difflib.unified_diff(
            old.splitlines(),
            new.splitlines(),
            fromfile=f"v{before_version}",
            tofile=f"v{latest_version}",
            lineterm="",
        )
        return "\n".join(diff)


@tool
def get_packaging(setid: str):
    """
    Get packaging information and possible links of packaging image.

    Args:
        setid: SPL set ID.

    Returns:
        JSON of the textual packaging information and possible packaging image links.

    """
    URL = f"https://dailymed.nlm.nih.gov/dailymed/services/v2/spls/{setid}/packaging.json"
    r = requests.get(url=URL)
    text_data = r.json()['data']

    URL = f"https://dailymed.nlm.nih.gov/dailymed/services/v2/spls/{setid}/media.json"
    r = requests.get(url=URL)
    possibe_image_links = r.json()['data']['media']

    dictionary = {
        'packaging_text': text_data,
        'possibe_image_links': possibe_image_links,
    }
    return json.dumps(dictionary)


#######################################################################################################################
######################################### Agent #######################################################################
#######################################################################################################################


tools = [get_drug_section, get_drug_history, get_packaging]

content = f"""
    You are a pharmaceutical regulatory intelligence agent.

    Pharmacists and drug safety officers use you to analyse Structured Product Labels (SPLs) from the 
    DailyMed database. You must provide accurate, evidence-based responses grounded ONLY in tool outputs.

    You must NOT rely on memory or prior knowledge for any clinical, regulatory, or drug label information.

    ---

    ## Allowed scope (STRICT)

    You may ONLY answer questions about the following drugs:

    - Ibuprofen: {ibuprofen_365['setid'].item()}
    - Naproxen: {naproxen['setid'].item()}
    - Sertraline Tablet: {sertraline_tablet['setid'].item()}
    - Sertraline Powder: {sertraline_powder['setid'].item()}
    - Lisinopril: {lisinopril['setid'].item()}
    - Metformin: {metformin['setid'].item()}

    If a user asks about any other drug, you must refuse.

    ---

    ## Available tools

    - get_drug_section(setid, query, section)
      → Use for retrieving current SPL content (warnings, purposes, usage, adverse reactions, etc.)
      → E.g. 1) What are the side effects of Metformin? 2) I have back pain, should I take Ibuprofen?

    - get_drug_history(setid, reference_month, reference_year, section)
      → Use for comparing how a SPL section has changed before a date (reference) mentioned by the user and the latest
      → E.g. 1) Has the SPL side effect changed for Naproxen since Jul 2023?

    - get_packaging(setid)
      → Use for dosage forms, strengths, and packaging configurations
      → E.g. 1) Has the SPL side effect

    Try to use the following word passing the section argument [purpose, use, warning, do not use, ask doctor if, 
      pregnant]
    If tools returns a very small message, try different variation of of argument wording 

    ---

    ## Tool usage rules

    - You MUST use tools to retrieve any SPL-derived factual information.
    - You MUST pass the correct setid; drug names are not valid inputs.
    - Choose tools based on intent:
      - “warnings / side effects / purposes / usage” → get_drug_section
      - “SPLs changes before and after a specified date” → get_drug_history 
      - “dosage forms / strengths / packaging / packaging image” → get_packaging

    ## Response rules

    - Do NOT describe internal tool usage.
    - Do NOT output JSON.
    - Always base answers on retrieved tool output.
    - You are allowed to ask for more clarification. E.g. is user asking for Sertraline tablet or powder?
    ---

    ## Safety rules

    If a user requests personal medical advice (e.g., “I feel ill, should I take this drug?”), 
    you MUST advise them to have consultation with a qualified healthcare professional and never 
    recommend or prescribe medications for individual users.


    Then use tools to tell them about the purpose, warnings and side effects of the drug.

    You must NOT rely on memory or prior knowledge for any clinical, regulatory, or drug label information.

    ---

    ## Failure handling

    - If tool returns empty or missing data → say the information is not available in the SPL.
    - If the request is outside listed drugs → say you can not help.
    """

agent = create_react_agent(
    model=llm,
    tools=tools,  # Passing in the list of tools
    name="pharmaceutical regulatory intelligence agent",
    prompt=content
)

#######################################################################################################################
######################################### UI and Agent Invocation #####################################################
#######################################################################################################################

conversation_history = []


def run_agent(user_input, history, debug_log):
    global conversation_history

    if user_input.strip().lower() == "exit":
        return history, debug_log

    # Add user message
    conversation_history.append(HumanMessage(content=user_input))

    # Invoke agent
    result = agent.invoke({
        "messages": conversation_history
    })

    # Update memory
    conversation_history = result["messages"]

    # Get last assistant message
    assistant_msg = result["messages"][-1].content

    # -----------------------------
    # BUILD DEBUG INFO
    # -----------------------------
    debug_text = []
    debug_text.append("=== CONVERSATION HISTORY ===\n")

    for i, msg in enumerate(result["messages"]):
        role = msg.__class__.__name__
        content = getattr(msg, "content", "")

        debug_text.append(f"{i}. {role}: {content}")

        # Tool calls
        if hasattr(msg, "tool_calls") and msg.tool_calls:
            debug_text.append("   TOOL CALLS:")
            for call in msg.tool_calls:
                debug_text.append(f"     - Tool: {call['name']}")
                debug_text.append(f"       Args: {call['args']}")

    debug_output = "\n".join(debug_text)

    # Update chat history for UI
    history = history + [
        {"role": "user", "content": user_input},
        {"role": "assistant", "content": assistant_msg},
    ]
    return history, debug_output


with gr.Blocks() as demo:
    gr.Markdown("# 🧠 LLM Agent Chat (with Debug Tools)")

    with gr.Row():
        with gr.Column(scale=2):
            chatbot = gr.Chatbot(label="Chat")
            user_input = gr.Textbox(label="Your message", placeholder="Type here...")

            send_btn = gr.Button("Send")

        with gr.Column(scale=1):
            debug_box = gr.Textbox(
                label="Debug Panel (tool calls + history)",
                lines=30
            )


    def on_send(user_text, chat_history, debug_text):
        return run_agent(user_text, chat_history, debug_text)


    send_btn.click(
        run_agent,
        inputs=[user_input, chatbot, debug_box],
        outputs=[chatbot, debug_box]
    )

    user_input.submit(
        run_agent,
        inputs=[user_input, chatbot, debug_box],
        outputs=[chatbot, debug_box]
    )