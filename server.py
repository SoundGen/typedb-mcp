import argparse
import os
import signal
import logging
from urllib.parse import urlsplit
from fastmcp import FastMCP
from starlette.concurrency import run_in_threadpool
from starlette.responses import JSONResponse
import config
import retrieve
from common import InputError, UpstreamError
from query import query as execute_query
from database import list_databases as db_list, create_database as db_create, delete_database as db_delete, database_schema as db_schema
from user import list_users as usr_list, create_user as usr_create, delete_user as usr_delete

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def query(query: str, database: str, transaction_type: str) -> str:
    """Executes given TypeQL query against the given database.
    
    Args:
        query: TypeQL query to be executed
        database: The name of the database against which the query will be executed
        transaction_type: Transaction type - "read" (for fetching data), "write" (for inserting data), or "schema" (for modifying the schema)
    
    Returns:
        Query results as JSON string
    
    Example:
        query("match $p isa person; fetch { $p.* };", "social_network")
    """
    return execute_query(query, database, transaction_type)


def database_list() -> str:
    """List all databases on the TypeDB server.
    
    Returns:
        JSON string containing list of databases
    """
    return db_list()


def database_create(name: str) -> str:
    """Create a new database on the TypeDB server.
    
    Args:
        name: Name of the database to create
    
    Returns:
        Success message
    """
    return db_create(name)


def database_delete(name: str) -> str:
    """Delete a database from the TypeDB server.
    
    Args:
        name: Name of the database to delete
    
    Returns:
        Success message
    """
    return db_delete(name)


def database_schema(name: str) -> str:
    """Get the complete database schema as TypeQL.
    
    Args:
        name: Name of the database
    
    Returns:
        Complete schema definition in TypeQL format (or empty string if no schema defined)
    """
    return db_schema(name)


def user_list() -> str:
    """List all users on the TypeDB server.
    
    Returns:
        JSON string containing list of users
    """
    return usr_list()


def user_create(username: str, password: str) -> str:
    """Create a new user on the TypeDB server.
    
    Args:
        username: Username for the new user
        password: Password for the new user
    
    Returns:
        Success message
    """
    return usr_create(username, password)


def user_delete(username: str) -> str:
    """Delete a user from the TypeDB server.
    
    Args:
        username: Username of the user to delete
    
    Returns:
        Success message
    """
    return usr_delete(username)


async def semantic_search(database: str, template: str, text: str, k: int = 5) -> dict:
    """Embeds the text and runs the named search template against the database with the vector bound to $q.

    Args:
        database: One of the databases the server was started with
        template: Name of a search template in the queries directory
        text: Free text to embed
        k: Number of results, 1-50 (default: 5)

    Returns:
        {template, model, dimension, results}; results are the template's fetch documents, best first
    """
    # Sync work (requests) must leave the event loop, else it blocks /health and other calls.
    return await run_in_threadpool(retrieve.retrieve, database, template, text, k)


def _host_allowed(header: str | None) -> bool:
    """Loopback names and the configured bind host; blocks DNS rebinding, where a web page reaches the route under another name."""
    try:
        host = urlsplit("//" + (header or "")).hostname
    except ValueError:
        return False
    allowed = {"127.0.0.1", "localhost", "::1"}
    if config.HOST not in ("0.0.0.0", "::"):  # a wildcard bind says nothing about the name callers use
        allowed.add(config.HOST.lower())
    return host in allowed


async def http_retrieve(request):
    """POST /v1/retrieve: same call as semantic_search; 400 {error} for bad input, 502 {error} for upstream failures."""
    # No auth on custom routes: Host and Content-Type checks keep browsers out (a JSON type forces a CORS preflight, which is never answered).
    if not _host_allowed(request.headers.get("host")):
        return JSONResponse({"error": "forbidden host"}, status_code=403)
    if request.headers.get("content-type", "").split(";")[0].strip().lower() != "application/json":
        return JSONResponse({"error": "content type must be application/json"}, status_code=415)
    try:
        try:
            body = await request.json()
        except ValueError:
            raise InputError("invalid request") from None
        if not isinstance(body, dict) or not {"database", "template", "text"} <= body.keys() or body.keys() - {"database", "template", "text", "k"}:
            raise InputError("invalid request")
        result = await run_in_threadpool(retrieve.retrieve, body["database"], body["template"], body["text"], body.get("k", 5))
    except InputError as e:  # the module's own messages never echo input
        return JSONResponse({"error": str(e)}, status_code=400)
    except UpstreamError as e:  # likewise never carries caller data or secrets
        return JSONResponse({"error": str(e)}, status_code=502)
    except Exception as e:
        logger.error("retrieve failed: %s", type(e).__name__)  # type only: the message may hold input
        return JSONResponse({"error": "internal error"}, status_code=500)
    return JSONResponse(result)


async def health(request):
    """GET /health: liveness of this process only, never touches TypeDB."""
    return JSONResponse({"status": "ok"})


def build_server(read_only: bool = False, search: bool = False) -> FastMCP:
    """Create the MCP server; in read-only mode only the read tools are registered."""
    mcp = FastMCP("TypeDB MCP Server")
    config.READ_ONLY = read_only  # one mode per process, like TYPEDB_URL
    for fn in (query, database_list, database_schema):
        mcp.tool(fn)
    if not read_only:
        for fn in (database_create, database_delete, user_list, user_create, user_delete):
            mcp.tool(fn)
    if search:
        mcp.tool(semantic_search)
        mcp.custom_route("/v1/retrieve", methods=["POST"])(http_retrieve)
    mcp.custom_route("/health", methods=["GET"])(health)
    return mcp


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="TypeDB MCP Server")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Interface to bind (default: 127.0.0.1; use 0.0.0.0 inside a container)")
    parser.add_argument("--port", type=int, default=8001, help="Port for the MCP server (default: 8001)")
    parser.add_argument("--typedb-address", type=str, required=True, help="Address for TypeDB's HTTP port (e.g., http://localhost:8000)")
    parser.add_argument("--typedb-username", type=str, default="admin", help="TypeDB username (default: admin)")
    # No %(default)s here: --help must never print the password.
    parser.add_argument("--typedb-password", type=str, default=os.environ.get("TYPEDB_PASSWORD", "password"), help="TypeDB password (default: env TYPEDB_PASSWORD, else the TypeDB default)")
    parser.add_argument("--read-only", action="store_true", help="Register only read tools and allow only read transactions")
    parser.add_argument("--no-token-reuse", action="store_true", help="Sign in on every TypeDB request instead of reusing the token")
    parser.add_argument("--queries-dir", type=str, help="Directory with search templates (<name>.tql) and embedding_info.tql")
    parser.add_argument("--database", action="append", help="Database that semantic search may use (repeatable)")
    parser.add_argument("--embedding-provider", choices=["openai"], help="Enable semantic search with this embedding provider (key from env OPENAI_API_KEY)")
    parser.add_argument("--embedding-model", type=str, help="Embedding model name; must equal the marker in every database")
    parser.add_argument("--embedding-dimensions", type=int, help="Embedding dimensions (1-65535); must equal the marker and the schema")
    parser.add_argument("--client-cosine", action="store_true", help="Rank candidates in the server instead of TypeDB's vector index (fallback for the alpha vector search; needs <name>.candidates.tql)")
    args = parser.parse_args(argv)
    given = {"--queries-dir": args.queries_dir, "--database": args.database,
             "--embedding-model": args.embedding_model, "--embedding-dimensions": args.embedding_dimensions}
    if args.embedding_provider is None:
        extra = [f for f, v in given.items() if v is not None]
        if extra:
            parser.error(f"{extra[0]} needs --embedding-provider")
        if args.client_cosine:
            parser.error("--client-cosine needs --embedding-provider")
    else:
        missing = [f for f, v in given.items() if v is None]
        if missing:
            parser.error(f"--embedding-provider needs {', '.join(missing)}")
        if not 1 <= args.embedding_dimensions <= 65535:
            parser.error("--embedding-dimensions must be 1-65535")
    return args


def main(argv=None) -> None:
    args = parse_args(argv)

    config.TYPEDB_URL = args.typedb_address
    config.TYPEDB_USERNAME = args.typedb_username
    config.TYPEDB_PASSWORD = args.typedb_password
    config.TOKEN_REUSE = not args.no_token_reuse
    config.HOST = args.host
    search = args.embedding_provider is not None
    if search:
        config.QUERIES_DIR = args.queries_dir
        config.DATABASES = tuple(args.database)
        config.EMBEDDING_PROVIDER = args.embedding_provider
        config.EMBEDDING_MODEL = args.embedding_model
        config.EMBEDDING_DIMENSIONS = args.embedding_dimensions
        config.CLIENT_COSINE = args.client_cosine
        retrieve.load_templates()
        retrieve.startup_check()  # exits 1 on any mismatch, before serving

    # Signal handler for graceful shutdown
    def handle_shutdown(signum, frame):
        logger.info("Received shutdown signal, initiating graceful shutdown...")

    # Register signal handlers
    signal.signal(signal.SIGINT, handle_shutdown)
    signal.signal(signal.SIGTERM, handle_shutdown)

    # Run server with increased graceful shutdown timeout
    logger.info(f"Starting TypeDB MCP Server on {args.host}:{args.port}")
    logger.info(f"Connecting to TypeDB at {args.typedb_address}")
    build_server(args.read_only, search).run(transport="http", host=args.host, port=args.port, uvicorn_config={"timeout_graceful_shutdown": 30})


if __name__ == "__main__":
    main()
