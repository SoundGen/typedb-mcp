# Global configuration - set by server.py at startup
TYPEDB_URL = None
TYPEDB_USERNAME = "admin"
TYPEDB_PASSWORD = "password"
READ_ONLY = False
TOKEN_REUSE = True
HOST = "127.0.0.1"  # interface this server binds; the retrieve route accepts it in the Host header
# Search settings - set by server.py when --embedding-provider is given
QUERIES_DIR = None
DATABASES = ()
EMBEDDING_PROVIDER = None
EMBEDDING_MODEL = None
EMBEDDING_DIMENSIONS = None
CLIENT_COSINE = False  # rank candidates in this process instead of TypeDB's vector index
