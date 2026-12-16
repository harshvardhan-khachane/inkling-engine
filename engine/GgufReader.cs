// Minimal GGUF header reader (v2/v3). Reads metadata and the tensor table only,
// never the weights, so it runs in well under a second even on a 13 GB file.
// Kept to C# 5 so Windows PowerShell 5.1's Add-Type can compile it.
using System;
using System.Collections.Generic;
using System.IO;
using System.Text;

public class GgufTensor
{
    public string Name;
    public long[] Dims;
    public uint Type;
    public long Offset;   // relative to the start of the data section
    public long Size;     // bytes, derived from the next tensor's offset
}

public class GgufFile
{
    public uint Version;
    public Dictionary<string, object> Meta = new Dictionary<string, object>();
    public List<GgufTensor> Tensors = new List<GgufTensor>();
    public long DataStart;
    public long FileSize;

    public static GgufFile Read(string path)
    {
        GgufFile g = new GgufFile();
        using (FileStream fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite, 1 << 20))
        using (BinaryReader br = new BinaryReader(fs, Encoding.UTF8))
        {
            g.FileSize = fs.Length;
            if (br.ReadUInt32() != 0x46554747) throw new InvalidDataException("not a GGUF file: " + path);
            g.Version = br.ReadUInt32();
            if (g.Version < 2) throw new InvalidDataException("GGUF v1 is not supported");
            long nTensors = (long)br.ReadUInt64();
            long nKv = (long)br.ReadUInt64();

            for (long i = 0; i < nKv; i++)
            {
                string key = ReadStr(br);
                uint type = br.ReadUInt32();
                g.Meta[key] = ReadValue(br, type, key);
            }

            for (long i = 0; i < nTensors; i++)
            {
                GgufTensor t = new GgufTensor();
                t.Name = ReadStr(br);
                uint nd = br.ReadUInt32();
                t.Dims = new long[nd];
                for (int d = 0; d < nd; d++) t.Dims[d] = (long)br.ReadUInt64();
                t.Type = br.ReadUInt32();
                t.Offset = (long)br.ReadUInt64();
                g.Tensors.Add(t);
            }

            long align = 32;
            object a;
            if (g.Meta.TryGetValue("general.alignment", out a)) align = Convert.ToInt64(a);
            g.DataStart = (fs.Position + align - 1) / align * align;
        }

        // Tensor byte sizes from consecutive offsets. This avoids hard-coding a ggml
        // type table, so new quant types (NVFP4, MXFP8, ...) are sized correctly too.
        List<GgufTensor> sorted = new List<GgufTensor>(g.Tensors);
        sorted.Sort(delegate (GgufTensor x, GgufTensor y) { return x.Offset.CompareTo(y.Offset); });
        long dataLen = g.FileSize - g.DataStart;
        for (int i = 0; i < sorted.Count; i++)
        {
            long end = (i + 1 < sorted.Count) ? sorted[i + 1].Offset : dataLen;
            sorted[i].Size = end - sorted[i].Offset;
        }
        return g;
    }

    static string ReadStr(BinaryReader br)
    {
        long n = (long)br.ReadUInt64();
        return Encoding.UTF8.GetString(br.ReadBytes((int)n));
    }

    static readonly int[] ScalarSize = { 1, 1, 2, 2, 4, 4, 4, 1, -1, -1, 8, 8, 8 };

    static object ReadValue(BinaryReader br, uint type, string key)
    {
        switch (type)
        {
            case 0: return br.ReadByte();
            case 1: return br.ReadSByte();
            case 2: return br.ReadUInt16();
            case 3: return br.ReadInt16();
            case 4: return br.ReadUInt32();
            case 5: return br.ReadInt32();
            case 6: return br.ReadSingle();
            case 7: return br.ReadByte() != 0;
            case 8: return ReadStr(br);
            case 9:
                {
                    uint et = br.ReadUInt32();
                    long n = (long)br.ReadUInt64();
                    if (n <= 512)
                    {
                        object[] arr = new object[n];
                        for (long i = 0; i < n; i++) arr[i] = ReadValue(br, et, key);
                        return arr;
                    }
                    SkipArray(br, et, n);   // tokenizer vocab etc.: keep only the length
                    return "[array of " + n + "]";
                }
            case 10: return br.ReadUInt64();
            case 11: return br.ReadInt64();
            case 12: return br.ReadDouble();
            default: throw new InvalidDataException("unknown GGUF value type " + type + " for key " + key);
        }
    }

    static void SkipArray(BinaryReader br, uint et, long n)
    {
        if (et == 8)
        {
            // Read instead of Seek: every Seek is a syscall, and the vocab has ~400k strings.
            byte[] scratch = new byte[4096];
            for (long i = 0; i < n; i++)
            {
                long len = (long)br.ReadUInt64();
                while (len > 0) { int r = br.Read(scratch, 0, (int)Math.Min(len, scratch.Length)); if (r <= 0) throw new EndOfStreamException(); len -= r; }
            }
            return;
        }
        if (et == 9)
        {
            for (long i = 0; i < n; i++) { uint t2 = br.ReadUInt32(); long n2 = (long)br.ReadUInt64(); SkipArray(br, t2, n2); }
            return;
        }
        br.BaseStream.Seek(n * ScalarSize[et], SeekOrigin.Current);
    }
}
