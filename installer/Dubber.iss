#ifndef AppVersion
  #define AppVersion "0.3.5"
#endif
[Setup]
AppId=Trimenor.Dubber
AppName=DUBBER
AppVersion={#AppVersion}
AppPublisher=Trimenor
DefaultDirName={localappdata}\\Programs\\DUBBER
DefaultGroupName=DUBBER
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir=..\\release
OutputBaseFilename=DUBBER_Setup_{#AppVersion}
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
UninstallDisplayIcon={app}\\Dubber.exe
CloseApplications=yes
RestartApplications=no
[Languages]
Name: "czech"; MessagesFile: "compiler:Languages\\Czech.isl"
Name: "english"; MessagesFile: "compiler:Default.isl"
[Files]
Source: "..\\dist\\Dubber\\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs
[Icons]
Name: "{group}\\DUBBER"; Filename: "{app}\\Dubber.exe"
Name: "{autodesktop}\\DUBBER"; Filename: "{app}\\Dubber.exe"; Tasks: desktopicon
[Tasks]
Name: "desktopicon"; Description: "Vytvořit zástupce na ploše"; Flags: unchecked
[Run]
Filename: "{app}\\Dubber.exe"; Description: "Spustit DUBBER"; Flags: nowait postinstall skipifsilent
