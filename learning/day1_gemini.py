from google import genai
from google.genai import types

client = genai.Client()  # reads GEMINI_API_KEY from the environment

# Paste a model name from your client.models.list() output (without "models/")
MODEL = "gemini-2.5-flash"


# ---------- Step 2: First call ----------
response = client.models.generate_content(
    model=MODEL,
    contents="In one sentence, what is a vector database?",
    config=types.GenerateContentConfig(max_output_tokens=300),
)
print("STEP 2:\n", response.text)
print(response.usage_metadata)  # look at prompt_token_count and candidates_token_count

# Try changing max_output_tokens to 20 and see what happens to the answer.
# Note: on some Gemini models, hidden "thinking" tokens count toward the cap,
# so the text may come back empty. If so, add this to the config:
#   thinking_config=types.ThinkingConfig(thinking_budget=0)


# ---------- Step 3: Ask something the model can't know ----------
question = "How many days of remote work per week are allowed at Zorvex Inc.?"

response = client.models.generate_content(
    model=MODEL,
    contents=question,
    config=types.GenerateContentConfig(max_output_tokens=300),
)
print("\nWITHOUT CONTEXT:\n", response.text)


# ---------- Step 4: Give it the context ----------
policy = """
Zorvex Inc. Remote Work Policy (2026):
Employees may work remotely up to 3 days per week.
Fridays are mandatory in-office days for all teams.
Exceptions require written approval from a department head.
"""

prompt = f"""Answer the question using only the policy below.
If the answer isn't in the policy, say you don't know.

Policy:
{policy}

Question: {question}"""

response = client.models.generate_content(
    model=MODEL,
    contents=prompt,
    config=types.GenerateContentConfig(max_output_tokens=300),
)
print("\nWITH CONTEXT:\n", response.text)


# ---------- Step 5 (stretch): a question the policy does NOT answer ----------
question2 = "What is the parental leave policy?"

prompt2 = f"""Answer the question using only the policy below.
If the answer isn't in the policy, say you don't know.

Policy:
{policy}

Question: {question2}"""

response = client.models.generate_content(
    model=MODEL,
    contents=prompt2,
    config=types.GenerateContentConfig(max_output_tokens=300),
)
print("\nSTRETCH (not in policy):\n", response.text)
