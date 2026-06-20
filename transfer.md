# Migration Guide: Transferring and Running on Windows

This guide provides step-by-step instructions to transfer the Offline Visual Assistant project from your macOS machine to a Windows machine and successfully run it.

---

## Preparation: Packaging the Codebase

1. **Clean Temporary Assets**: Remove logs and temporary outputs to keep the transfer size small. Keep only custom-saved chat history files if you want to migrate them.
2. **Compress the Folder**: Compress the entire `AI Powered Image Description` directory into a `.zip` file on your macOS machine.
3. **Transfer the Archive**: Use a USB drive, cloud storage (Google Drive, OneDrive), or local network transfer (like SMB or shared folder) to copy the `.zip` file onto the target Windows machine.
4. **Extract**: Extract the zip archive to your preferred directory on the Windows machine (e.g., `C:\Projects\visual_assistant`).

---

## Method 1: Running via Docker Desktop (Recommended)

This is the easiest and most reliable method because all machine learning libraries (PyTorch, Whisper, YOLO) and system-level engines (Tesseract OCR, `espeak-ng` Text-to-Speech) are pre-packaged inside the Docker image.

### Step 1: Install Docker Desktop on Windows
1. Download Docker Desktop for Windows from the [Docker Desktop Official Site](https://www.docker.com/products/docker-desktop/).
2. Run the installer and ensure **"Use WSL 2 instead of Hyper-V (recommended)"** is checked during installation.
3. Restart your computer if prompted to complete the WSL 2 setup.

### Step 2: Set up WSL 2 (if not already active)
If Docker warns that the WSL 2 kernel is missing:
1. Open PowerShell as Administrator and run:
   ```powershell
   wsl --install
   ```
2. Restart your computer. This will install Ubuntu and the WSL 2 Linux kernel.

### Step 3: Run the Application
1. Open **Windows Terminal**, **PowerShell**, or **Git Bash**.
2. Navigate to your project directory:
   ```powershell
   cd "C:\Projects\visual_assistant"
   ```
3. Build and launch the containers:
   ```powershell
   docker compose up --build -d
   ```
4. Wait for Docker to download the base image layers and compile the environment.
5. Open your web browser and go to `http://localhost:8000/`.

---

## Method 2: Running Natively on Windows (No Docker)

Use this method if you do not want to install Docker Desktop or prefer native execution to utilize local GPUs.

### Step 1: Install Python
1. Download Python 3.11 (specifically 3.11.x) from the [Python Downloads Page](https://www.python.org/downloads/release/python-3119/).
2. Run the installer and check the box that says **"Add Python 3.11 to PATH"** before clicking **Install Now**.

### Step 2: Install Native Dependencies
Because Windows does not have a native package manager like `apt`, you must install external engines manually:

#### A. Tesseract OCR (For Image Text Extraction)
1. Download the Windows installer from [UB Mannheim Tesseract Wiki](https://github.com/UB-Mannheim/tesseract/wiki).
2. Install it. By default, it installs to:
   `C:\Program Files\Tesseract-OCR`
3. Add Tesseract to the Environment variables:
   - Search for **"Edit the system environment variables"** in the Windows Start menu.
   - Click **Environment Variables...**.
   - Under **System variables**, select `Path` and click **Edit...**.
   - Click **New** and paste `C:\Program Files\Tesseract-OCR`.
   - Click **OK** to save.

#### B. espeak-ng (For Text-to-Speech)
1. Download the latest `.msi` package from the [espeak-ng GitHub Releases](https://github.com/espeak-ng/espeak-ng/releases).
2. Install it. By default, it installs to:
   `C:\Program Files\eSpeak NG`
3. Add the bin folder to your Environment Variables `Path`:
   - Follow the same steps as Tesseract and add `C:\Program Files\eSpeak NG` (or wherever `espeak-ng.exe` is located).

### Step 3: Install and Run Ollama for Windows
1. Download and run the native [Ollama for Windows installer](https://ollama.com/download/windows).
2. Once installed, Ollama will run as a taskbar tray icon.
3. Open a command prompt and download the Gemma model:
   ```cmd
   ollama pull gemma4:e2b
   ```

### Step 4: Install Python Packages & Launch
1. Open PowerShell or Command Prompt.
2. Navigate to the `backend` directory:
   ```cmd
   cd "C:\Projects\visual_assistant\backend"
   ```
3. Install the requirements:
   ```cmd
   pip install -r requirements.txt
   ```
4. Start the FastAPI server using Uvicorn:
   ```cmd
   uvicorn app:app --host 0.0.0.0 --port 8000
   ```
5. Open `http://localhost:8000/` in your browser.

---

## Troubleshooting Common Windows Issues

* **File Path Length Limit**: Windows has a default 260-character path limit. If extracting the project fails, extract it directly to `C:\Projects` rather than deep inside user subfolders.
* **Execution Policy Error**: If script execution is blocked in PowerShell, open PowerShell as Administrator and run:
  ```powershell
  Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope LocalMachine
  ```
* **CUDA/GPU Detection**: If you want YOLO or Whisper to run on an Nvidia GPU, make sure you install [Nvidia CUDA Toolkit](https://developer.nvidia.com/cuda-downloads) and install the GPU-enabled version of PyTorch:
  ```cmd
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
  ```
