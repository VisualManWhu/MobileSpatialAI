import Foundation

public enum ZipError: Error, LocalizedError {
    case tooLarge
    case cannotCreate(String)

    public var errorDescription: String? {
        switch self {
        case .tooLarge: return "拍摄包超过 4 GB，请分段拍摄"
        case .cannotCreate(let p): return "无法创建文件：\(p)"
        }
    }
}

/// ZIP writer with stored (uncompressed) entries: everything in a capture package is JPEG / PNG already.
/// No ZIP64, so the archive must stay under 4 GB (the server's upload limit is 4 GB as well).
public final class ZipWriter {
    private struct Entry {
        let name: Data
        let crc: UInt32
        let size: UInt32
        let offset: UInt32
    }

    private let handle: FileHandle
    private var entries: [Entry] = []
    private var offset: UInt64 = 0
    /// Fixed DOS time 2026-01-01 00:00 so identical content gives identical bytes.
    private let dosTime: UInt16 = 0
    private let dosDate: UInt16 = UInt16((2026 - 1980) << 9 | 1 << 5 | 1)

    public init(url: URL) throws {
        FileManager.default.createFile(atPath: url.path, contents: nil)
        guard let h = try? FileHandle(forWritingTo: url) else { throw ZipError.cannotCreate(url.path) }
        handle = h
    }

    public func add(name: String, data: Data) throws {
        let crc = CRC32.checksum(data)
        guard data.count < Int(UInt32.max), offset + UInt64(data.count) + 1024 < UInt64(UInt32.max) else { throw ZipError.tooLarge }
        let nameData = Data(name.utf8)
        var h = Data()
        h.appendLE32(0x0403_4B50)
        h.appendLE16(20)  // version needed
        h.appendLE16(0x0800)  // UTF-8 names
        h.appendLE16(0)  // stored
        h.appendLE16(dosTime)
        h.appendLE16(dosDate)
        h.appendLE32(crc)
        h.appendLE32(UInt32(data.count))
        h.appendLE32(UInt32(data.count))
        h.appendLE16(UInt16(nameData.count))
        h.appendLE16(0)
        h.append(nameData)
        entries.append(Entry(name: nameData, crc: crc, size: UInt32(data.count), offset: UInt32(offset)))
        try write(h)
        try write(data)
    }

    public func addFile(name: String, url: URL) throws {
        try add(name: name, data: try Data(contentsOf: url))
    }

    public func finish() throws {
        let cdStart = offset
        for e in entries {
            var c = Data()
            c.appendLE32(0x0201_4B50)
            c.appendLE16(20)  // made by
            c.appendLE16(20)
            c.appendLE16(0x0800)
            c.appendLE16(0)
            c.appendLE16(dosTime)
            c.appendLE16(dosDate)
            c.appendLE32(e.crc)
            c.appendLE32(e.size)
            c.appendLE32(e.size)
            c.appendLE16(UInt16(e.name.count))
            c.appendLE16(0)  // extra
            c.appendLE16(0)  // comment
            c.appendLE16(0)  // disk
            c.appendLE16(0)  // internal attrs
            c.appendLE32(0)  // external attrs
            c.appendLE32(e.offset)
            c.append(e.name)
            try write(c)
        }
        guard entries.count < 65535, offset < UInt64(UInt32.max) else { throw ZipError.tooLarge }
        var end = Data()
        end.appendLE32(0x0605_4B50)
        end.appendLE16(0)
        end.appendLE16(0)
        end.appendLE16(UInt16(entries.count))
        end.appendLE16(UInt16(entries.count))
        end.appendLE32(UInt32(offset - cdStart))
        end.appendLE32(UInt32(cdStart))
        end.appendLE16(0)
        try write(end)
        try handle.close()
    }

    private func write(_ d: Data) throws {
        try handle.write(contentsOf: d)
        offset += UInt64(d.count)
    }
}
