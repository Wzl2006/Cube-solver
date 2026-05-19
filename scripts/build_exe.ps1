param(
    [string]$PyInstallerArgs = ""
)

python -m PyInstaller .\cube_solver.spec --noconfirm $PyInstallerArgs
