# Start Backend server 1 on this computer (Windows PowerShell):
#   .\run.ps1
# Uses the model files copied to D:\EE\models, so nothing is downloaded.
# Change the two paths below if your models are somewhere else, or remove
# them to download the models from Hugging Face on the first start.

$env:CHAT_MODEL = "D:\EE\models\SmolLM2-360M-Instruct"
$env:IMAGE_MODEL = "D:\EE\models\stable-diffusion-v1-5"
$env:PORT = "5000"

# Show the address the phone must use: this computer's IPv4 address on the
# Wi-Fi / hotspot network (192.168.x.x). Both devices must be on that network.
$ips = Get-NetIPAddress -AddressFamily IPv4 -PrefixOrigin Dhcp -ErrorAction SilentlyContinue |
    Select-Object -ExpandProperty IPAddress
foreach ($ip in $ips) {
    Write-Host "Phone URL: http://${ip}:$env:PORT" -ForegroundColor Green
}

& "$PSScriptRoot\.venv\Scripts\python.exe" "$PSScriptRoot\app.py"
