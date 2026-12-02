Saved beemu machines, copied from ~/Library/Application Support/beemu (last updated 2026-12-02,
on the Mac where the project lived at /Users/davedoane/Desktop/BeOS/Emulator/beemu).

To restore on another Mac:
    mkdir -p ~/Library/Application\ Support/beemu/VMs
    cp saved-machines/*.beemuvm ~/Library/Application\ Support/beemu/VMs/
    cp saved-machines/last-vm ~/Library/Application\ Support/beemu/

The hda lines are absolute paths (/Users/davedoane/Desktop/BeOS/Emulator/beemu/images/...).
If the project folder or user name differs, fix them in place, e.g.
    sed -i '' "s#/Users/davedoane/#$HOME/#" ~/Library/Application\ Support/beemu/VMs/*.beemuvm
or open the machine in the launcher (Edit...) and choose the disk again.

The disk images (images/*.raw) are not in git: copy them across by hand. Both machines keep
disk changes, so a test boot with --vm writes to the image; use --hda (RAM overlay) for tests.
