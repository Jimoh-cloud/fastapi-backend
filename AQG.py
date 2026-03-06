
async def serve_frontend():
    """Serve the frontend"""
    return FileResponse("static/index.html")


@app.get("/{full_path:path}")
async def catch_all(full_path: str):
    """Catch-all route for SPA"""
    return FileResponse("static/index.html")


# ==================== Run with: python main.py ====================

if __name__ == "__main__":
    import uvicorn

    # Try different ports if 8000 is busy
    ports_to_try = [8000, 8001, 8002, 8003, 8004, 8005]

    print("\n" + "=" * 50)
    print("Starting DeepMind Physics Quiz Server...")
    print("=" * 50)

    for port in ports_to_try:
        try:
            print(f"\n📡 Trying port {port}...")

            # Run with the current port
            uvicorn.run(app, host="0.0.0.0", port=port)
            break  # If successful, break the loop

        except OSError as e:
            if "10048" in str(e) or "Address already in use" in str(e):
                print(f"   Port {port} is in use, trying next...")
                continue
            else:
                print(f"   Error: {e}")
                break