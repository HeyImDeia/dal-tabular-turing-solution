# stop my own background processes whose command line matches a pattern; never the calling shell. usage: killmatch.ps1 -Pat 'regex' [-List]
param([string]$Pat,[switch]$List)
$all=Get-CimInstance Win32_Process
$me=@($PID);$p=$all|Where-Object{$_.ProcessId -eq $PID};while($p -and $p.ParentProcessId -and ($me -notcontains $p.ParentProcessId)){$me+=$p.ParentProcessId;$q=$p.ParentProcessId;$p=$all|Where-Object{$_.ProcessId -eq $q}}
$t=$all|Where-Object{($_.Name -in 'python.exe','bash.exe') -and ($_.CommandLine -match $Pat) -and ($me -notcontains $_.ProcessId) -and ($_.CommandLine -notmatch 'killmatch')}
foreach($x in $t){'{0} {1} {2}' -f $x.ProcessId,$x.Name,$x.CommandLine.Substring(0,[math]::Min(130,$x.CommandLine.Length));if(-not $List){Stop-Process -Id $x.ProcessId -Force -Confirm:$false -ErrorAction SilentlyContinue}}
# workers of killed pools exit on their own; list what is left

