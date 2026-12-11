; Compile with Inno Setup 6.7.3+ (major 6). Version 7 requires explicit testing.
#if Ver < EncodeVer(6, 7, 3)
  #error "Inno Setup 6.7.3 or newer is required; old compilers are refused."
#endif
; SourcePath is the directory containing this file, independent of current cwd.
#define ProjectRoot AddBackslash(SourcePath) + ".."
#define AppName "Workplace Guard"
#define AppExeName "WorkplaceGuard.exe"
#ifdef InstallScope
  #if InstallScope != "all-users"
    #error "Only the all-users administrator installer is supported."
  #endif
#endif
#define SetupFileStem "WorkplaceGuard-Setup-v"
#ifndef Distribution
  #define Distribution ProjectRoot + "\dist\WorkplaceGuard"
#endif

#if !FileExists(Distribution + "\" + AppExeName)
  #error "Build dist\WorkplaceGuard with scripts\build.ps1 before compiling Setup."
#endif
#if !FileExists(Distribution + "\WorkplaceGuardCLI.exe")
  #error "Developer diagnostics executable is missing. Rebuild with scripts\build.ps1."
#endif
; ProductVersion is generated from workplace_guard/version.py by the spec.
; Reading the built EXE also keeps direct ISCC compilation version-consistent.
#define AppVersion GetStringFileInfo(Distribution + "\" + AppExeName, "ProductVersion")
#define AppFileVersion GetFileVersion(Distribution + "\" + AppExeName)
#if AppVersion == ""
  #error "Executable has no ProductVersion. Rebuild with scripts\build.ps1."
#endif
; End users must never discover missing models after installation. All assets
; below are required by the current onedir layout and validated before Setup.
#define BundleRoot Distribution + "\_internal"
#if !FileExists(BundleRoot + "\helpers\WorkplaceGuardCameraProbe.exe") || !FileExists(BundleRoot + "\assets\camera_devices\metadata.cs")
  #error "Required camera metadata helper is missing. Rebuild with scripts/build.ps1."
#endif
#if !FileExists(BundleRoot + "\models\yolo11n.pt")
  #error "Required bundled YOLO11n model is missing. Rebuild with scripts\build.ps1."
#endif
#if !FileExists(BundleRoot + "\models\yolo11n-pose.pt")
  #error "Required bundled YOLO11n-pose model is missing. Rebuild with scripts\build.ps1."
#endif
#if !FileExists(BundleRoot + "\models\face_detection_yunet_2023mar.onnx")
  #error "Required bundled YuNet model is missing. Rebuild with scripts\build.ps1."
#endif
#if !FileExists(BundleRoot + "\models\face_recognition_sface_2021dec.onnx")
  #error "Required bundled SFace model is missing. Rebuild with scripts\build.ps1."
#endif
#if !FileExists(BundleRoot + "\cv2\data\haarcascade_frontalface_default.xml")
  #error "Required bundled OpenCV Haar XML is missing. Rebuild with scripts\build.ps1."
#endif
#if !FileExists(BundleRoot + "\config\defaults.json") || !FileExists(BundleRoot + "\config\face-models.json")
  #error "Required bundled configuration is missing. Rebuild with scripts\build.ps1."
#endif
#if !FileExists(BundleRoot + "\PySide6\plugins\platforms\qwindows.dll")
  #error "Required Qt Windows platform plugin is missing. Rebuild with scripts\build.ps1."
#endif
#if !FileExists(BundleRoot + "\assets\ui\arrow-up.svg") || !FileExists(BundleRoot + "\assets\ui\arrow-down.svg") || !FileExists(BundleRoot + "\assets\ui\check.svg")
  #error "Required dark theme icons are missing. Rebuild with scripts\build.ps1."
#endif

[Setup]
AppId={{BE416CBB-64C3-43F8-B462-A37BBFC1C793}
AppName={#AppName}
AppVersion={#AppVersion}
AppVerName={#AppName} {#AppVersion}
AppPublisher=Workplace Guard Project
AppCopyright=Copyright © 2026 Workplace Guard Project
VersionInfoVersion={#AppFileVersion}
VersionInfoProductName={#AppName}
VersionInfoProductVersion={#AppVersion}
VersionInfoCompany=Workplace Guard Project
VersionInfoDescription=Workplace Guard Setup
VersionInfoCopyright=Copyright © 2026 Workplace Guard Project
VersionInfoOriginalFileName={#SetupFileStem}{#AppVersion}.exe
DefaultDirName={autopf}\{#AppName}
DefaultGroupName={#AppName}
DisableProgramGroupPage=yes
PrivilegesRequired=admin
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
OutputDir={#ProjectRoot}\dist\installer
OutputBaseFilename={#SetupFileStem}{#AppVersion}
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
UninstallDisplayIcon={app}\{#AppExeName}
CloseApplications=yes
RestartApplications=no
#if FileExists(ProjectRoot + "\assets\workplace_guard.ico")
SetupIconFile={#ProjectRoot}\assets\workplace_guard.ico
#endif

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"
Name: "russian"; MessagesFile: "compiler:Languages\Russian.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Files]
; Only application binaries are owned by the uninstaller. Profiles, settings,
; snapshots and SQLite remain in each user's LOCALAPPDATA\WorkplaceGuard.
; Stable AppId/DefaultDirName preserve the install location during upgrades.
Source: "{#Distribution}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\{#AppName}"; Filename: "{app}\{#AppExeName}"; WorkingDir: "{app}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\{#AppExeName}"; WorkingDir: "{app}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#AppExeName}"; Description: "{cm:LaunchProgram,{#AppName}}"; WorkingDir: "{app}"; Flags: nowait postinstall skipifsilent unchecked runasoriginaluser
