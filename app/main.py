




from fastapi import FastAPI



app = FastAPI(
    title="Neural Computing — Training as a Service",
    description="API to launch and track training runs on the C++ neural models.",
    version="0.1.0",
)




@app.get("/health")
def health():
    """Liveness probe. Returns 200 while the service is running."""
    return {"status": "ok"}
