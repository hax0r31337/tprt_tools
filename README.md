# tprt_tools

> I found out that frontier models are capable of oneshotting such tool, it might be the time to stop gatekeeping it.

Static unpacker for Tencent ACE packer/encryption on Android.

# tpdata.py

```bash
python tpdata.py global-metadata.dat out.dat
```

Decrypts sealed asset files

# unpack.py

```bash
unpack.py game.apk out/
# or
unpack.py splits/ out/
```

Unpacks packed .so native libraries for analyzation
