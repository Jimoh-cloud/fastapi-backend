import os
import sys
import uvicorn
import socket
import subprocess
import time
import webbrowser
from datetime import datetime


def print_banner():
    """Print a beautiful banner"""
    banner = f"""
    ╔════════════════════════════════════════════════════════════╗
    ║                 DeepMind Academy Portal                    ║
    ║                    Backend Server                          ║
    ╚════════════════════════════════════════════════════════════╝
    """
    print(banner)


def find_available_port(start_port=8001, max_attempts=10):
    """Find an available port starting from start_port"""
    for port in range(start_port, start_port + max_attempts):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(('127.0.0.1', port))
                return port
            except OSError:
                continue
    return None


def kill_process_on_port(port):
    """Kill any process using the specified port"""
    try:
        if os.name == 'nt':  # Windows
            # Find processes using the port
            result = subprocess.run(
                f'netstat -ano | findstr :{port}',
                shell=True,
                capture_output=True,
                text=True
            )

            killed_pids = []
            for line in result.stdout.split('\n'):
                if f':{port}' in line:
                    parts = line.strip().split()
                    if parts and parts[-1].isdigit():
                        pid = parts[-1]
                        if pid not in killed_pids:
                            print(f"  🔪 Killing process {pid} on port {port}")
                            subprocess.run(f'taskkill /F /PID {pid}', shell=True, capture_output=True)
                            killed_pids.append(pid)
                            time.sleep(0.5)

            if killed_pids:
                print(f"  ✅ Killed {len(killed_pids)} process(es) on port {port}")
            else:
                print(f"  ℹ️  No processes found on port {port}")

    except Exception as e:
        print(f"  ❌ Error killing process: {e}")


def check_database():
    """Check if database exists and is accessible"""
    db_file = "./deepmind_portal.db"
    if os.path.exists(db_file):
        size = os.path.getsize(db_file)
        print(f"  📁 Database found: {db_file} ({size:,} bytes)")
        return True
    else:
        print(f"  📁 Database will be created on first run")
        return False


def open_browser(url):
    """Open browser after a short delay"""
    time.sleep(3)
    try:
        webbrowser.open(url)
        print(f"  🌐 Browser opened to {url}")
    except:
        pass


if __name__ == "__main__":
    # Clear screen
    os.system('cls' if os.name == 'nt' else 'clear')

    print_banner()
    print(f"  🕒 Starting at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()

    # Step 1: Check database
    print("📊 Step 1: Checking database...")
    check_database()
    print()

    # Step 2: Clean up ports
    print("🧹 Step 2: Cleaning up ports...")
    kill_process_on_port(8000)
    kill_process_on_port(8001)
    kill_process_on_port(8002)
    print()

    # Step 3: Find available port
    print("🔍 Step 3: Finding available port...")
    port = find_available_port(8001)
    if not port:
        print("❌ No available ports found!")
        print("   Please close some applications and try again.")
        sys.exit(1)

    print(f"  ✅ Using port: {port}")
    print()

    # Step 4: Display server information
    print("🚀 Step 4: Starting server...")
    print()
    print("╔════════════════════════════════════════════════════════════╗")
    print("║                    SERVER INFORMATION                      ║")
    print("╠════════════════════════════════════════════════════════════╣")
    print(f"║  • Server URL: http://127.0.0.1:{port}                      ║")
    print(f"║  • API Docs:   http://127.0.0.1:{port}/docs                 ║")
    print(f"║  • Health:     http://127.0.0.1:{port}/ping                  ║")
    print("╠════════════════════════════════════════════════════════════╣")
    print("║  • Admin Login:  admin@deepmind.com / admin123             ║")
    print("║  • Student Login: student@test.com / student123            ║")
    print("╚════════════════════════════════════════════════════════════╝")
    print()
    print("⚠️  Press Ctrl+C to stop the server")
    print("=" * 60)
    print()

    # Auto-open browser
    try:
        import threading

        threading.Thread(target=open_browser, args=(f"http://127.0.0.1:{port}/docs",), daemon=True).start()
    except:
        pass

    # Run the server
    try:
        uvicorn.run(
            "main:app",
            host="127.0.0.1",
            port=port,
            reload=True,
            log_level="info"
        )
    except KeyboardInterrupt:
        print("\n\n👋 Server stopped by user")
    except Exception as e:
        print(f"\n❌ Server error: {e}")
    finally:
        print("\n📝 Thank you for using DeepMind Academy Portal!")