on run
	set launcherPath to POSIX path of (path to resource "launcher.sh")
	try
		do shell script "/bin/zsh " & quoted form of launcherPath
	on error errMsg number errNum
		set logPath to (POSIX path of (path to home folder)) & "Library/Logs/GenLayer.log"
		display alert "GenLayerを起動できませんでした" message (errMsg & return & return & "詳細ログ: " & logPath) as critical
	end try
end run
