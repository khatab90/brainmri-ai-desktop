; Inno Setup 6 script for BrainMRI AI (per-user install, no administrator rights needed).
;   ISCC.exe /DAppVersion=0.3.1 /DSourceDir=..\dist\BrainMRI-AI /DOutputDir=..\release packaging\installer.iss
#ifndef AppVersion
  #error AppVersion must be defined (/DAppVersion=x.y.z)
#endif
#ifndef SourceDir
  #define SourceDir "..\dist\BrainMRI-AI"
#endif
#ifndef OutputDir
  #define OutputDir "..\release"
#endif

[Setup]
AppId={{6E0C8B0E-5B7B-4C0B-9E55-2C6A2F4B9A11}
AppName=BrainMRI AI
AppVersion={#AppVersion}
AppVerName=BrainMRI AI {#AppVersion}
AppPublisher=Khatab Ahmed
AppComments=Research and education software. Not a medical device.
DefaultDirName={autopf}\BrainMRI AI
DefaultGroupName=BrainMRI AI
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
LicenseFile=license_notice.txt
OutputDir={#OutputDir}
OutputBaseFilename=BrainMRI-AI-{#AppVersion}-win64-setup
SetupIconFile=..\src\brainmri\resources\icons\app.ico
UninstallDisplayIcon={app}\BrainMRI-AI.exe
UninstallDisplayName=BrainMRI AI {#AppVersion}
; The ~0.8 GB bundle exceeds what the 32-bit compiler can address with large LZMA dictionaries, so compression
; runs in Inno Setup's separate (64-bit on 64-bit Windows) compressor process.
Compression=lzma2/max
SolidCompression=yes
LZMAUseSeparateProcess=yes
LZMANumBlockThreads=2
WizardStyle=modern
CloseApplications=yes

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
; Checked by default (also for silent installs): the installer adds a desktop shortcut unless the user clears it.
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[Files]
Source: "{#SourceDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
; The AppUserModelID equals the one the app sets for its process (brainmri.ui.winshell), so the running window
; and the shortcuts are one taskbar item that shows the application icon.
Name: "{autoprograms}\BrainMRI AI"; Filename: "{app}\BrainMRI-AI.exe"; AppUserModelID: "BrainMRI-AI"
Name: "{autodesktop}\BrainMRI AI"; Filename: "{app}\BrainMRI-AI.exe"; AppUserModelID: "BrainMRI-AI"; Tasks: desktopicon

[Run]
Filename: "{app}\BrainMRI-AI.exe"; Description: "{cm:LaunchProgram,BrainMRI AI}"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
Type: filesandordirs; Name: "{app}\_internal\__pycache__"
