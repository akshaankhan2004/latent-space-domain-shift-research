"""Run the local research platform API."""

import uvicorn


if __name__ == "__main__":
    uvicorn.run("domain_shift.platform.api:app", host="0.0.0.0", port=8000, reload=False)
