import os
import logging
from dotenv import load_dotenv

import google.generativeai as genai

# LLAMAINDEX IMPORTS

from llama_index.core import (
    VectorStoreIndex,
    SimpleDirectoryReader,
    StorageContext,
    load_index_from_storage,
    Settings,
)

from llama_index.embeddings.huggingface import (
    HuggingFaceEmbedding,
)

from llama_index.core.llms import (
    CustomLLM,
    CompletionResponse,
    CompletionResponseGen,
    LLMMetadata,
)

from llama_index.core.llms.callbacks import (
    llm_completion_callback,
)

# LOGGING CONFIGURATION

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)

# LOAD ENV VARIABLES

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not GEMINI_API_KEY:

    raise ValueError(
        "❌ GEMINI_API_KEY not found in .env file"
    )

# CONFIGURE GEMINI

genai.configure(api_key=GEMINI_API_KEY)

logger.info("✅ Gemini API configured successfully")

# CUSTOM GEMINI LLM

class GeminiLLM(CustomLLM):

    # Gemini Model
    model_name: str = "models/gemini-2.5-flash"

    @property
    def metadata(self):

        return LLMMetadata(
            context_window=8192,
            num_output=1024,
            model_name=self.model_name,
        )

    @llm_completion_callback()
    def complete(
        self,
        prompt: str,
        **kwargs
    ):

        try:

            print(f"\n🚀 Using Gemini Model: {self.model_name}")

            model = genai.GenerativeModel(
                self.model_name
            )

            response = model.generate_content(
                prompt
            )

            return CompletionResponse(
                text=response.text
            )

        except Exception as e:

            logger.error(
                f"❌ Gemini completion error: {e}"
            )

            return CompletionResponse(
                text=f"Gemini API Error:\n{str(e)}"
            )

    @llm_completion_callback()
    def stream_complete(
        self,
        prompt: str,
        **kwargs
    ) -> CompletionResponseGen:

        response = self.complete(
            prompt,
            **kwargs
        )

        yield response

# SET GLOBAL SETTINGS

Settings.llm = GeminiLLM()

Settings.embed_model = HuggingFaceEmbedding(
    model_name="BAAI/bge-small-en-v1.5"
)

logger.info(
    "✅ Gemini LLM and HuggingFace Embedding initialized"
)

# STORAGE DIRECTORY

PERSIST_DIR = "./storage"

# LOAD OR CREATE INDEX

try:

    if (
        os.path.exists(PERSIST_DIR)
        and os.listdir(PERSIST_DIR)
    ):

        logger.info(
            "📂 Loading existing index from storage..."
        )

        storage_context = (
            StorageContext.from_defaults(
                persist_dir=PERSIST_DIR
            )
        )

        index = load_index_from_storage(
            storage_context
        )

        logger.info(
            "✅ Existing index loaded successfully"
        )

    else:

        logger.info(
            "📄 Reading PDF documents from data folder..."
        )

        documents = (
            SimpleDirectoryReader(
                "data"
            ).load_data()
        )

        if not documents:

            raise ValueError(
                "❌ No PDF files found inside data folder"
            )

        logger.info(
            f"✅ Loaded {len(documents)} document(s)"
        )

        logger.info(
            "🧠 Creating vector index..."
        )

        index = VectorStoreIndex.from_documents(
            documents
        )

        logger.info(
            "💾 Saving index to storage..."
        )

        index.storage_context.persist(
            persist_dir=PERSIST_DIR
        )

        logger.info(
            "✅ Index created and saved successfully"
        )

except Exception as e:

    logger.error(
        f"❌ Error while creating/loading index: {e}"
    )

    raise

# CREATE QUERY ENGINE

try:

    query_engine = index.as_query_engine(
        similarity_top_k=3
    )

    logger.info(
        "✅ Query engine ready"
    )

except Exception as e:

    logger.error(
        f"❌ Failed to create query engine: {e}"
    )

    raise

# TERMINAL CHAT LOOP

print("\n" + "=" * 60)

print(
    "🤖 RAG Chatbot using LlamaIndex + Gemini"
)

print("Type 'exit' to quit")

print("=" * 60)

while True:

    try:

        user_query = input(
            "\n💬 Ask your question: "
        )

        if user_query.lower() == "exit":

            print(
                "👋 Exiting chatbot..."
            )

            break

        if not user_query.strip():

            print(
                "⚠️ Please enter a valid question"
            )

            continue

        logger.info(
            f"🔍 User Query: {user_query}"
        )

        response = query_engine.query(
            user_query
        )

        print("\n📌 Answer:\n")

        print(response)

    except KeyboardInterrupt:

        print(
            "\n👋 Program interrupted by user"
        )

        break

    except Exception as e:

        logger.error(
            f"❌ Error during query: {e}"
        )

        print(
            "⚠️ Something went wrong while processing your query"
        )