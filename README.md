# rag-via-mcp
Projet ayant pour but de référencer des données personnelles (PDF) en local enregistrées dans une base chromadb, à appeler avec un serveur MCP (fastmcp) avec LMStudio faisant tourner un LLM en local.

Configuration de MCP Setting mcp.json dans LMStudio :
>{
>  "mcpServers": {
>    "ChromaDB_Query": {
>      "command": "/Users/moi/venv-chromadb/bin/python3.14",
>      "args": [
>        "/Users/moi/Script-via-LMStudio.py"
>      ]
>    }
>  }
>}
