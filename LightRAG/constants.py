"""
Centralized configuration constants for LightRAG.

This module defines default values for configuration constants used across
different parts of the LightRAG system. Centralizing these values ensures
consistency and makes maintenance easier.
"""

# Default values for server settings
DEFAULT_WOKERS = 2
DEFAULT_MAX_GRAPH_NODES = 1000

# Default values for extraction settings
DEFAULT_SUMMARY_LANGUAGE = "English"  # Default language for document processing
DEFAULT_MAX_GLEANING = 1

# Number of description fragments to trigger LLM summary
DEFAULT_FORCE_LLM_SUMMARY_ON_MERGE = 8
# Max description token size to trigger LLM summary
DEFAULT_SUMMARY_MAX_TOKENS = 1200
# Recommended LLM summary output length in tokens
DEFAULT_SUMMARY_LENGTH_RECOMMENDED = 600
# Maximum token size sent to LLM for summary
DEFAULT_SUMMARY_CONTEXT_SIZE = 12000
# Default entities to extract if ENTITY_TYPES is not specified in .env.
# Vendor- and model-agnostic types for switchgear and circuit-breaker technical
# documentation (any manufacturer / series). The comments give illustrative,
# NON-EXHAUSTIVE examples only; the LLM is free to extract entities outside these
# types (classified as "Other") and to coin new specific entities as the text requires.
DEFAULT_ENTITY_TYPES = [
    "CircuitBreaker",  # any breaker family/frame/size (air, molded-case, vacuum, drawout, fixed); e.g. Emax 2 E1.2/E2.2/E4.2/E6.2
    "Switchgear",  # switchboards, metal-enclosed/metal-clad assemblies, lineups, cubicles, cradles/fixed parts, mobile parts
    "TripUnit",  # electronic/solid-state/electromechanical protection releases (e.g. Ekip Dip, Ekip Touch, Ekip Hi-Touch, Ekip G Touch)
    "RatingPlug",  # interchangeable module defining the rated/nominal current (In) of the trip unit
    "ProtectionFunction",  # protection elements and their ANSI/IEC codes (L overload, S short-time, I instantaneous, G ground fault, UV/OV, directional, etc.)
    "Measurement",  # telemetry/metering quantities captured by the breaker (current, voltage, power, energy, frequency, harmonics/THD, power quality)
    "Component",  # contacts, arc chutes, operating mechanism, poles, springs, current/voltage sensors
    "Accessory",  # coils/releases (YO/YC/YU), motor operators, auxiliary/position contacts, interlocks, racking devices, locks, add-on modules
    "Terminal",  # power-circuit connection interfaces (rear horizontal/vertical, front, extended front)
    "CommunicationModule",  # fieldbus/network interfaces and protocols (Modbus RTU/TCP, Profibus/Profinet, IEC 61850, EtherNet/IP, etc.)
    "SoftwareFunction",  # logic/automation functions (load shedding, automatic transfer switch, synchrocheck, power control, zone selectivity)
    "Specification",  # rated voltage, continuous/uninterrupted current, interrupting/withstand capacity, poles, performance class
    "Parameter",  # numeric values with units e.g. 600V, 6000A, 200kA, 50/60Hz, time delays, trip thresholds
    "Standard",  # standards (UL, ANSI/IEEE, IEC, NEMA, CSA, ISO) and document/instruction/order codes
    "Procedure",  # installation, racking, maintenance, testing, retrofit, interlock operation
    "Material",  # contact alloys, insulation, enclosure materials
    "Manufacturer",  # producer/vendor of the equipment (e.g. ABB, Westinghouse, Eaton)
    "Document",  # catalogs, instruction books, wiring diagrams, ordering codes, technical sheets, digital tools/software
]

# Separator for graph fields
GRAPH_FIELD_SEP = "<SEP>"

# Query and retrieval configuration defaults
DEFAULT_TOP_K = 40
DEFAULT_CHUNK_TOP_K = 20
DEFAULT_MAX_ENTITY_TOKENS = 6000
DEFAULT_MAX_RELATION_TOKENS = 8000
DEFAULT_MAX_TOTAL_TOKENS = 30000
DEFAULT_COSINE_THRESHOLD = 0.2
DEFAULT_RELATED_CHUNK_NUMBER = 5
DEFAULT_KG_CHUNK_PICK_METHOD = "VECTOR"
# Deprated: history message have negtive effect on query performance
DEFAULT_HISTORY_TURNS = 0

# Rerank configuration defaults
DEFAULT_MIN_RERANK_SCORE = 0.0
DEFAULT_RERANK_BINDING = "null"

# File path configuration for vector and graph database(Should not be changed, used in Milvus Schema)
DEFAULT_MAX_FILE_PATH_LENGTH = 32768

# Default temperature for LLM
DEFAULT_TEMPERATURE = 1.0

# Async configuration defaults
DEFAULT_MAX_ASYNC = 4  # Default maximum async operations
DEFAULT_MAX_PARALLEL_INSERT = 2  # Default maximum parallel insert operations

# Embedding configuration defaults
DEFAULT_EMBEDDING_FUNC_MAX_ASYNC = 8  # Default max async for embedding functions
DEFAULT_EMBEDDING_BATCH_NUM = 10  # Default batch size for embedding computations

# Gunicorn worker timeout
DEFAULT_TIMEOUT = 210

# Default llm and embedding timeout
DEFAULT_LLM_TIMEOUT = 180
DEFAULT_EMBEDDING_TIMEOUT = 30

# Logging configuration defaults
DEFAULT_LOG_MAX_BYTES = 10485760  # Default 10MB
DEFAULT_LOG_BACKUP_COUNT = 5  # Default 5 backups
DEFAULT_LOG_FILENAME = "lightrag.log"  # Default log filename

# Ollama server configuration defaults
DEFAULT_OLLAMA_MODEL_NAME = "lightrag"
DEFAULT_OLLAMA_MODEL_TAG = "latest"
DEFAULT_OLLAMA_MODEL_SIZE = 7365960935
DEFAULT_OLLAMA_CREATED_AT = "2024-01-15T00:00:00Z"
DEFAULT_OLLAMA_DIGEST = "sha256:lightrag"
