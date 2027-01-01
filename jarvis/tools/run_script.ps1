# run_script.ps1: reads ONE script from the model, decides what kind it is, and
# runs it only if that is allowed. Called by commands.py, never by hand.
#
# Why PowerShell judges PowerShell: searching the text for "Remove-Item" is easy
# to fool (aliases like "rm", quotes, a name glued together from pieces). Windows
# ships the real parser, which turns a script into a tree of commands (an AST,
# "abstract syntax tree"). We walk that tree and compare every command with a list
# of ones that only LOOK. Anything not on the list counts as a change, so a
# command nobody thought of is asked about instead of slipping through.
#
# In  (stdin, UTF-8 JSON): {"script": "...", "allow": "none" | "look" | "gentle" | "all"}
# Out (stdout, UTF-8): first line = JSON {"kind": "...", "changes": [...]}, then the
# script's own output if it ran.
#   kind: "look"   only reads; always runs
#         "gentle" small changes that are easy to undo (a new folder, a power plan)
#         "change" anything else
#         "broken" not valid PowerShell; "changes" holds the error
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'   # progress bars would end up in the output
$utf8 = New-Object Text.UTF8Encoding $false
[Console]::OutputEncoding = $utf8
$reader = New-Object IO.StreamReader ([Console]::OpenStandardInput()), $utf8
$job = $reader.ReadToEnd() | ConvertFrom-Json

# Commands that change nothing and contact nobody.
$look = @'
Get-ChildItem Get-Item Get-ItemProperty Get-ItemPropertyValue Get-Content Get-Process Get-Service Get-CimInstance
Get-WmiObject Get-Volume Get-Disk Get-PhysicalDisk Get-Partition Get-PSDrive Get-ComputerInfo Get-HotFix Get-Date
Get-Culture Get-TimeZone Get-Location Get-Command Get-Member Get-Package Get-AppxPackage Get-StartApps Get-NetAdapter
Get-NetIPAddress Get-NetIPConfiguration Get-NetTCPConnection Get-NetRoute Get-DnsClientServerAddress
Get-NetAdapterStatistics Get-NetConnectionProfile Get-ScheduledTask Get-ScheduledTaskInfo Get-WinEvent Get-EventLog
Get-Counter Get-PnpDevice Get-PnpDeviceProperty Get-Printer Get-PrintJob Get-MpComputerStatus Get-FileHash Get-Acl
Get-AuthenticodeSignature Get-Random Get-Variable Get-LocalUser Get-SmbShare Get-StorageReliabilityCounter
Test-Path Resolve-Path Split-Path Join-Path Convert-Path Measure-Object Measure-Command Select-Object Select-String
Sort-Object Group-Object Where-Object ForEach-Object Compare-Object Format-Table Format-List Format-Wide Out-String
Out-Null Out-Default Out-Host Write-Output Write-Host Write-Warning Write-Error ConvertTo-Json ConvertFrom-Json
ConvertTo-Csv ConvertFrom-Csv Import-Csv New-TimeSpan New-Object Start-Sleep Set-StrictMode Set-Location
Push-Location Pop-Location Set-Variable
ipconfig systeminfo tasklist whoami hostname driverquery findstr netstat powercfg robocopy reg sc.exe where.exe
'@ -split '\s+' | Where-Object { $_ }
# Programs that look with some words and change things with others: what must be there.
$lookOnlyWith = @{
    'powercfg' = '^[/-](l|list|q|query|getactivescheme|a|availablesleepstates|lastwake|waketimers|requests)$'
    'reg' = '^query$'; 'sc.exe' = '^(query|queryex|qc|qdescription)$'; 'robocopy' = '^/L$'
}
$lookNever = @{ 'robocopy' = '^/(LOG|UNILOG|SAVE|MOV|MOVE|JOB)'; 'ipconfig' = '^/(release|renew|flush|register|set)'
                'tasklist' = '^/S$'; 'systeminfo' = '^/S$'; 'driverquery' = '^/S$'; 'powercfg' = '^[/-](setactive|change|x|h|hibernate|import|delete|d)$' }
# "On another computer" and "as another user" are never just looking.
$away = '^(ComputerName|CimSession|Session|Credential|Cn|ConnectionUri|AsJob|ThrottleLimit|OutVariable|PipelineVariable)$'
# Methods on objects and classes that only work something out.
$methods = @'
ToString Split Replace Substring StartsWith EndsWith Contains ContainsKey ContainsValue IndexOf LastIndexOf ToLower ToUpper
ToLowerInvariant ToUpperInvariant Trim TrimStart TrimEnd PadLeft PadRight Insert Join Format Concat IsNullOrEmpty
IsNullOrWhiteSpace Equals Compare CompareTo Round Floor Ceiling Truncate Abs Min Max Pow Sqrt Log Log10 Parse TryParse
AddDays AddHours AddMinutes AddSeconds AddMonths AddYears Subtract FromSeconds FromMinutes FromHours FromDays Match Matches
IsMatch Escape GetEnumerator GetType ToArray ToList Add AddRange Push Pop Peek Enqueue Dequeue Append AppendLine Count Sort
Reverse GetFileName GetFileNameWithoutExtension GetExtension GetDirectoryName GetPathRoot Combine GetFolderPath
EnumerateFiles EnumerateDirectories EnumerateFileSystemInfos EnumerateFileSystemEntries GetFiles GetDirectories
GetFileSystemInfos Exists GetDrives FromFileTime ToLocalTime ToUniversalTime ToShortDateString ToShortTimeString Where new
MoveNext Dispose Refresh TryGetValue Keys Values
'@ -split '\s+' | Where-Object { $_ }
$types = '^(System\.)?(Math|DateTime|String|TimeSpan|Int32|Int64|Double|Decimal|Int|Long|Regex|Text\.RegularExpressions\.Regex|Text\.StringBuilder|IO\.(Path|Directory|DirectoryInfo|DriveInfo|FileInfo|SearchOption)|Environment|Guid|Array|Collections\.[\w.]+(\[.+\])?|PSCustomObject|Diagnostics\.Stopwatch)$'

$changes = New-Object Collections.Generic.List[string]
$script:hard = $false   # did anything go beyond "gentle"?
function Add-Change($node, [bool]$gentle = $false) {
    $text = ($node.Extent.Text -replace '\s+', ' ')
    if ($text.Length -gt 110) { $text = $text.Substring(0, 107) + '...' }
    if (-not $changes.Contains($text)) { $changes.Add($text) }
    if (-not $gentle) { $script:hard = $true }
}

function Test-Gentle($name, $node) {
    # Small, easy to undo, and written out in full (no value worked out while it runs).
    $words = @($node.CommandElements | Select-Object -Skip 1)
    # Which plan is fine to look up first: the worst a wrong value can do is pick another plan.
    if ($name -eq 'powercfg' -and $words.Count -eq 2 -and $words[0].Extent.Text -match '^[/-]setactive$') { return $true }
    if ($words | Where-Object { $_ -isnot [Management.Automation.Language.ConstantExpressionAst] -and
            $_ -isnot [Management.Automation.Language.CommandParameterAst] }) { return $false }
    $text = $node.Extent.Text
    switch ($name) {
        'New-Item' { return $text -notmatch '-F|Link|Junction|-Value' -and $text -match 'Directory' }
        'powercfg' { return $text -match '[/-](setactive|change|x)\b' }
        { $_ -in 'Set-ItemProperty', 'New-ItemProperty' } {
            # Your own settings only, and not the corners that make programs start or that switch rules off.
            return $text -match '(HKCU:|HKEY_CURRENT_USER)' -and
                $text -notmatch 'CurrentVersion\\Run|Policies|Environment|Classes|Command|Winlogon|Shell Folders|Load\b'
        }
    }
    return $false
}

$tokens = $null; $errors = $null
$tree = [Management.Automation.Language.Parser]::ParseInput($job.script, [ref]$tokens, [ref]$errors)
if ($errors) {
    [Console]::WriteLine((@{ kind = 'broken'; changes = @($errors | Select-Object -First 3 | ForEach-Object { "line $($_.Extent.StartLineNumber): $($_.Message)" }) } | ConvertTo-Json -Compress))
    exit
}
# Functions the script makes itself may be called: what is inside them is judged like the rest.
$own = @($tree.FindAll({ $args[0] -is [Management.Automation.Language.FunctionDefinitionAst] }, $true) | ForEach-Object { $_.Name })

foreach ($node in $tree.FindAll({ $true }, $true)) {
    switch ($node.GetType().Name) {
        'CommandAst' {
            $first = $node.CommandElements[0]
            if ($first -is [Management.Automation.Language.ScriptBlockExpressionAst]) { break }  # & { ... }: its inside is judged
            $name = $node.GetCommandName()
            if (-not $name) { Add-Change $node; break }          # the name is worked out while it runs: can't be judged
            # Only when nothing else has that name: otherwise a function that is never made
            # (if ($false) { function Remove-Item {} }) would hide a call to the real one.
            if ($own -contains $name -and -not (Get-Command $name -ErrorAction SilentlyContinue)) { break }
            $alias = Get-Alias -Name $name -ErrorAction SilentlyContinue
            if ($alias) { $name = $alias.Definition }
            $name = $name -replace '^(ipconfig|systeminfo|tasklist|whoami|hostname|driverquery|findstr|netstat|powercfg|robocopy|reg)\.exe$', '$1'
            $words = @($node.CommandElements | Select-Object -Skip 1)
            $texts = @($words | ForEach-Object { $_.Extent.Text.Trim('"', "'") })
            $named = @($words | Where-Object { $_ -is [Management.Automation.Language.CommandParameterAst] } | ForEach-Object { $_.ParameterName })
            # @splat hides which inputs are given.
            $hidden = @($words | Where-Object { $_ -is [Management.Automation.Language.VariableExpressionAst] -and $_.Splatted }).Count
            $fine = ($look -contains $name) -and -not $hidden -and -not ($named | Where-Object { $_ -match $away })
            if ($fine -and $lookOnlyWith[$name]) { $fine = [bool]($texts | Where-Object { $_ -match $lookOnlyWith[$name] }) }
            if ($fine -and $lookNever[$name]) { $fine = -not ($texts | Where-Object { $_ -match $lookNever[$name] }) }
            # "| ForEach-Object Delete" calls a method by its name: only { blocks } can be judged.
            if ($fine -and $name -eq 'ForEach-Object') {
                $fine = -not ($words | Where-Object { $_ -isnot [Management.Automation.Language.ScriptBlockExpressionAst] -and
                        -not ($_ -is [Management.Automation.Language.CommandParameterAst] -and $_.ParameterName -match '^(Begin|Process|End)$') })
            }
            if ($fine -and $name -eq 'New-Object') { $fine = $texts.Count -ge 1 -and ($texts | Where-Object { $_ -match $types -or $_ -match '^(PSObject|pscustomobject)$' }) -and -not ($named -match '^C') }
            if (-not $fine) { Add-Change $node (Test-Gentle $name $node) }
        }
        'InvokeMemberExpressionAst' {
            $ok = $node.Member -is [Management.Automation.Language.StringConstantExpressionAst] -and $methods -contains $node.Member.Value
            # A file has a Replace too, and it overwrites another file. On a bare $variable we can't tell which one it is.
            if ($ok -and $node.Member.Value -eq 'Replace' -and $node.Expression -is [Management.Automation.Language.VariableExpressionAst]) { $ok = $false }
            if ($ok -and $node.Static) {
                $ok = $node.Expression -is [Management.Automation.Language.TypeExpressionAst] -and $node.Expression.TypeName.FullName -match $types
            }
            if (-not $ok) { Add-Change $node }
        }
        'AssignmentStatementAst' {
            # $x = 1 and $table['a'] = 1 stay inside the script. $file.IsReadOnly = $true or $env:PATH = ... may not.
            $left = $node.Left
            while ($left -is [Management.Automation.Language.ConvertExpressionAst] -or $left -is [Management.Automation.Language.IndexExpressionAst]) {
                $left = if ($left -is [Management.Automation.Language.IndexExpressionAst]) { $left.Target } else { $left.Child }
            }
            if ($left -isnot [Management.Automation.Language.VariableExpressionAst] -or $left.VariablePath.IsDriveQualified) { Add-Change $node }
        }
        'UnaryExpressionAst' {
            if ($node.TokenKind -match 'PlusPlus|MinusMinus' -and $node.Child -isnot [Management.Automation.Language.VariableExpressionAst] -and
                $node.Child -isnot [Management.Automation.Language.IndexExpressionAst]) { Add-Change $node }
        }
        'FileRedirectionAst' { if ($node.Location.Extent.Text -notmatch '^(\$null|NUL)$') { Add-Change $node } }
        { $_ -in 'UsingStatementAst', 'TypeDefinitionAst', 'ConfigurationDefinitionAst', 'DynamicKeywordStatementAst' } { Add-Change $node }
        { $_ -in 'StringConstantExpressionAst', 'ExpandableStringExpressionAst' } {
            # \\server\share: even reading it sends your sign-in to that computer.
            if ($node.Value -match '^(\\\\|//)(?![?.]\\[A-Za-z]:)') { Add-Change $node }
        }
    }
}

$kind = if ($script:hard) { 'change' } elseif ($changes.Count) { 'gentle' } else { 'look' }
[Console]::WriteLine((@{ kind = $kind; changes = @($changes) } | ConvertTo-Json -Compress))
$rank = @{ none = -1; look = 0; gentle = 1; change = 2; all = 2 }
if ($rank[$kind] -gt $rank[[string]$job.allow]) { exit }

$ErrorActionPreference = 'Continue'
# One line at a time, so what was printed before a time-out is not lost.
& ([scriptblock]::Create($job.script)) 2>&1 | Out-String -Stream -Width 180 | ForEach-Object { [Console]::WriteLine($_.TrimEnd()) }
