
import os
import subprocess

projects = [
    "Camera_Estimation",
    "HOG_SVM_Gesture_Recognition",
    "Hand_Gesture_Recognition",
    "Hand_Tracking_Optical_Flow",
    "Optic_Disc_Detection"
]

def run_command(command, cwd):
    try:
        result = subprocess.run(
            command,
            cwd=cwd,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )
        return True, result.stdout.strip()
    except subprocess.CalledProcessError as e:
        return False, e.stderr.strip()

base_dir = os.getcwd()

print("# Repository Sync Report\n")

for project in projects:
    project_path = os.path.join(base_dir, project)
    if not os.path.exists(project_path):
        continue

    print(f"Syncing {project}...")
    
    # Check status
    _, status = run_command(["git", "status", "--porcelain"], project_path)
    
    if status:
        print("  - Changes detected.")
        run_command(["git", "add", "."], project_path)
        success, msg = run_command(["git", "commit", "-m", "Updates and new data"], project_path)
        if success:
            print("  - Committed changes.")
        else:
            print(f"  - Commit failed: {msg}")
    else:
        print("  - No local changes to commit.")
        
    # Push
    print("  - Pushing to remote...")
    # 'git push' assumes tracking branch is set (which we did with -u)
    success, msg = run_command(["git", "push"], project_path)
    if success:
        print("  - Push successful.")
    else:
        # If upstream not set for some reason
        success, msg = run_command(["git", "push", "-u", "origin", "main"], project_path)
        if success:
             print("  - Push successful (set upstream).")
        else:
             print(f"  - Push failed: {msg}")
             
    print("-" * 30)

print("\nAll repositories synced.")
