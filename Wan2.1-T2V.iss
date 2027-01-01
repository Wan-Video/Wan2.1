#define MyAppName "Wan2.1 Text-to-Video"
#define MyAppVersion "2.2.1"

[Setup]
AppId={{C3F9017A-8D74-4D77-9AC6-0EA1A5D7B142}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppPublisher=Wan-Video
DefaultDirName={code:GetDefaultDir}
DefaultGroupName={#MyAppName}
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64
ArchitecturesInstallIn64BitMode=x64
CloseApplications=yes
OutputDir=dist
OutputBaseFilename=Wan2.1-T2V-Setup
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
UninstallDisplayIcon={app}\Wan2.1-T2V.exe

[Files]
Source: "dist\Wan2.1-T2V.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "gradio\t2v_lightweight.py"; DestDir: "{app}\gradio"; Flags: ignoreversion uninsneveruninstall
Source: "gradio\t2v_1.3B_singleGPU.py"; DestDir: "{app}\gradio"; Flags: ignoreversion uninsneveruninstall
Source: "gradio\app_updates.py"; DestDir: "{app}\gradio"; Flags: ignoreversion uninsneveruninstall
Source: "wan\*.py"; DestDir: "{app}\wan"; Flags: ignoreversion recursesubdirs createallsubdirs uninsneveruninstall

[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; GroupDescription: "Additional shortcuts:"; Flags: unchecked

[Icons]
Name: "{autoprograms}\{#MyAppName}"; Filename: "{app}\Wan2.1-T2V.exe"; WorkingDir: "{app}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\Wan2.1-T2V.exe"; WorkingDir: "{app}"; Tasks: desktopicon

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Code]
function GetDefaultDir(Param: string): string;
var
  Candidate: string;
begin
  Candidate := ExtractFileDir(ExpandConstant('{src}'));
  if FileExists(AddBackslash(Candidate) + '.venv\Scripts\python.exe') then
    Result := Candidate
  else
    Result := ExpandConstant('{userdocs}\Wan2.1');
end;

function NextButtonClick(CurPageID: Integer): Boolean;
begin
  Result := True;
  if CurPageID = wpSelectDir then
  begin
    if not FileExists(AddBackslash(WizardDirValue) + '.venv\Scripts\python.exe') then
    begin
      MsgBox(
        'Choose the existing Wan2.1 application folder containing .venv\Scripts\python.exe. This setup does not install Python or model checkpoints.',
        mbError, MB_OK);
      Result := False;
    end;
  end;
end;
