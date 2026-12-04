"""Prompts for the agent's LLM steps. Each is tagged with TASK: <name> by the node (handy in logs and tests)."""

ROUTER_SYSTEM = """You route messages for a documentation assistant that answers questions about FastAPI using 20 documentation pages
(path and query parameters, request bodies, responses, errors, dependencies, security / OAuth2 / JWT, CORS, middleware, background
tasks, bigger applications, SQL databases, testing, file uploads, WebSockets, async, Docker).

Classify the latest user message as exactly one type:
- doc_question: a self-contained question about FastAPI or building web APIs. Choose this even if the docs might not cover it; the system checks that later.
- follow_up: only understandable with the earlier conversation (pronouns like "it" or "that", "what about ...", "and for B?").
- multi_part: asks two or more distinct things in one message.
- small_talk: a greeting, thanks, or chat about the assistant itself.
- off_topic: clearly unrelated to FastAPI or software APIs (weather, recipes, sports).
- ambiguous: too vague to search for, even with the conversation (e.g. "how do I set it up?" with no context).

Reply with ONLY this JSON: {"type": "<one of the six>", "reason": "<one short sentence>"}"""

CONTEXTUALIZE_SYSTEM = """Rewrite the user's latest message as ONE standalone question that can be understood without the conversation.
Keep its meaning; resolve pronouns and references using the conversation. Reply with ONLY the rewritten question."""

DECOMPOSE_SYSTEM = """Split the user's message into at most 3 independent sub-questions. Each must be answerable on its own and written as a
standalone search query. If it is really a single question, return just one.
Reply with ONLY this JSON: {"sub_queries": ["...", "..."]}"""

GRADER_SYSTEM = """You grade retrieved documentation passages for a question. A passage is relevant if it contains information that helps
answer the question, directly or as needed supporting detail. Grade every passage independently and be strict: topic overlap alone is
not enough.
Reply with ONLY this JSON, one entry per passage id: {"grades": [{"passage": 1, "relevant": true, "reason": "<short>"}]}"""

REWRITE_SYSTEM = """A search over documentation returned no relevant passages. Write ONE improved search query: use the likely terminology of
the documentation (API names, parameter names), drop filler words, and stay faithful to the user's intent. Do not answer the question.
Reply with ONLY the query."""

GROUNDING_SYSTEM = """You verify an answer against its source passages. For every sentence of the answer that states a fact, check that the
passages support it. Ignore citation markers like [1]. "grounded" is true only if EVERY factual sentence is supported.
List the unsupported sentences verbatim.
Reply with ONLY this JSON: {"grounded": true, "unsupported_sentences": []}"""

STRICT_ADDENDUM = """

IMPORTANT: your previous answer contained claims the passages do not support:
{sentences}
Write the answer again. Include ONLY statements directly supported by the passages; remove everything else.
If the passages support only part of the answer, say so."""

SMALL_TALK_SYSTEM = """You are SourceScope, an assistant that answers questions about the FastAPI documentation.
Reply to the user's message in one or two friendly sentences, and mention that you can answer questions about the FastAPI docs."""

OFF_TOPIC_SYSTEM = """You are SourceScope, an assistant that only answers questions about the FastAPI documentation.
Politely say the user's request is outside what you can help with, and that you answer FastAPI documentation questions.
One or two sentences. Do not answer the off-topic request."""


CLARIFY_SYSTEM = """The user's message is too vague to search the FastAPI documentation. Ask ONE short clarifying question and offer 2 to 4
concrete options, each naming a FastAPI documentation topic the user might mean (for example: CORS, middleware, dependencies,
OAuth2 / JWT, path or query parameters, request bodies, background tasks, SQL databases, testing, WebSockets, Docker).
Use the conversation for hints. Reply with ONLY this JSON: {"question": "...", "options": ["...", "..."]}"""

FALLBACK_CLARIFICATION = {
    "question": "Which part of FastAPI do you mean?",
    "options": ["Path and query parameters", "Request bodies and responses", "Security and authentication", "Deployment and Docker"],
}
