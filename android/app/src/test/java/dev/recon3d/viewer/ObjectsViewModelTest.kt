package dev.recon3d.viewer

import dev.recon3d.net.ApiException
import dev.recon3d.net.ObjectsStatus
import dev.recon3d.rooms.CaptureRecord
import dev.recon3d.rooms.RoomRepository
import dev.recon3d.upload.FakeApi
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.test.TestScope
import kotlinx.coroutines.test.advanceTimeBy
import kotlinx.coroutines.test.advanceUntilIdle
import kotlinx.coroutines.test.runCurrent
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.ByteArrayOutputStream
import java.io.File
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream
import kotlin.time.Duration.Companion.seconds

@OptIn(ExperimentalCoroutinesApi::class)
class ObjectsViewModelTest {
    @get:Rule val tmp = TemporaryFolder()

    private val api = FakeApi()
    private lateinit var repo: RoomRepository
    private lateinit var scenesDir: File
    private lateinit var room: String
    private val cap = "cap-20261107-120000-000"

    @Before fun setUp() {
        repo = RoomRepository(tmp.root)
        scenesDir = File(tmp.root, "rooms")
        room = repo.createRoom("办公室").id
        val scene = File(scenesDir, "$room/$cap/scene.splat").apply { parentFile!!.mkdirs(); writeBytes(ByteArray(64)) }
        repo.addCapture(room, CaptureRecord(id = cap, zipPath = "", jobId = "j", state = "done", scenePath = scene.path))
        api.objectsZip = fakeZip(objectsJson(count = 1))
    }

    private fun TestScope.vm() = ObjectsViewModel(api, repo, scenesDir, poll = 3.seconds, scope = this)

    private fun rec() = repo.capture(room, cap)

    private fun objectsJson(count: Int) = """{"version":1,"job_id":"j","frames_used":2,"gaussians":2,"objects":[""" +
        (1..count).joinToString(",") {
            """{"id":$it,"label":"cup","label_zh":"杯子","score":0.7,"views":2,"center":[0,0,0],
               "bbox":{"min":[0,0,0],"max":[1,1,1]},"gaussian_count":1,"thumb":"thumbs/$it.jpg"}"""
        } + """],"relations":[]}"""

    private fun fakeZip(json: String): ByteArray {
        val out = ByteArrayOutputStream()
        ZipOutputStream(out).use { z ->
            z.putNextEntry(ZipEntry("objects.json")); z.write(json.toByteArray()); z.closeEntry()
            z.putNextEntry(ZipEntry("objects.bin")); z.write(byteArrayOf(1, 0, 0, 0)); z.closeEntry()
            z.putNextEntry(ZipEntry("thumbs/1.jpg")); z.write(byteArrayOf(9)); z.closeEntry()
        }
        return out.toByteArray()
    }

    @Test fun startRequestsPollsDownloadsAndUnzips() = runTest {
        val vm = vm()
        api.objectsStatuses.addAll(
            listOf(
                ObjectsStatus("queued", 0f, "排队中", 0),
                ObjectsStatus("running", 0.42f, "识别物体 (检测)", 0),
                ObjectsStatus("done", 1f, "完成", 1),
            ),
        )
        vm.start(room, cap); runCurrent()
        assertEquals(listOf("j"), api.requestObjectsCalls)
        assertEquals("queued", rec().objectsState)
        assertEquals("排队中", objectsChipLabel(rec()))
        advanceTimeBy(3.seconds); runCurrent()
        assertEquals("识别物体 (检测) 42%", objectsChipLabel(rec()))
        advanceUntilIdle()
        val r = rec()
        assertEquals("done", r.objectsState)
        assertEquals(1, r.objectsCount)
        assertEquals("物体 (1)", objectsChipLabel(r))
        assertTrue(r.objectsPath!!.endsWith(File.separator + "objects"))
        assertTrue(File(r.objectsPath!!, "objects.json").isFile)
        assertTrue(File(r.objectsPath!!, "objects.bin").isFile)
        assertTrue(File(r.objectsPath!!, "thumbs/1.jpg").isFile)
        assertFalse(File(scenesDir, "$room/$cap/objects.tmp").exists())
    }

    @Test fun rerunKeepsOldTableUntilNewOneLands() = runTest {
        val vm = vm()
        api.objectsStatuses.add(ObjectsStatus("done", 1f, "完成", 1))
        vm.start(room, cap); advanceUntilIdle()
        val oldPath = rec().objectsPath!!
        api.objectsZip = fakeZip(objectsJson(count = 2))
        api.objectsStatuses.addAll(listOf(ObjectsStatus("running", 0.1f, "识别物体 (检测)", 0), ObjectsStatus("done", 1f, "完成", 2)))
        vm.start(room, cap); runCurrent()
        assertEquals("running", rec().objectsState)
        assertEquals(oldPath, rec().objectsPath) // still viewable while the new run goes
        assertTrue(File(oldPath, "objects.json").readText().contains("\"id\":1"))
        advanceUntilIdle()
        assertEquals(2, rec().objectsCount)
        assertEquals(2, ObjectsTable.load(File(rec().objectsPath!!)).objects.size)
    }

    @Test fun serverFailureKeepsOldTableAndShowsReason() = runTest {
        val vm = vm()
        api.objectsStatuses.add(ObjectsStatus("done", 1f, "完成", 1))
        vm.start(room, cap); advanceUntilIdle()
        val oldPath = rec().objectsPath
        api.objectsStatuses.add(ObjectsStatus("failed", 0.3f, "显存不足，请降低分辨率或改用服务器", 0))
        vm.start(room, cap); advanceUntilIdle()
        val r = rec()
        assertEquals("failed", r.objectsState)
        assertEquals(oldPath, r.objectsPath)
        assertEquals("重试识别", objectsChipLabel(r))
        assertEquals("识别失败：显存不足，请降低分辨率或改用服务器", objectsFailureText(r))
    }

    @Test fun startWithoutServerJobFails() = runTest {
        repo.editCapture(room, cap) { it.copy(jobId = null) }
        vm().start(room, cap); advanceUntilIdle()
        assertEquals("failed", rec().objectsState)
        assertEquals(MSG_OBJECTS_NO_JOB, rec().objectsMessage)
        assertTrue(api.requestObjectsCalls.isEmpty())
    }

    @Test fun requestErrorSurfacesServerDetail() = runTest {
        api.requestObjectsFailure = ApiException("任务尚未完成", code = 409)
        vm().start(room, cap); advanceUntilIdle()
        assertEquals("failed", rec().objectsState)
        assertEquals("任务尚未完成", rec().objectsMessage)
    }

    @Test fun jobGoneWhilePollingFails() = runTest {
        api.objectsStatuses.add(ObjectsStatus("queued", 0f, "排队中", 0))
        api.failJobOnce(ApiException("任务不存在", code = 404))
        val vm = vm()
        vm.start(room, cap); runCurrent()
        advanceUntilIdle()
        assertEquals("failed", rec().objectsState)
        assertEquals("任务不存在", rec().objectsMessage)
    }

    @Test fun resumeContinuesAQueuedRecord() = runTest {
        repo.editCapture(room, cap) { it.copy(objectsState = "running", objectsProgress = 0.5f) }
        api.objectsStatuses.add(ObjectsStatus("done", 1f, "完成", 1))
        vm().resume(room, cap); advanceUntilIdle()
        assertEquals("done", rec().objectsState)
        assertTrue(api.requestObjectsCalls.isEmpty()) // resume polls, never re-requests
    }

    @Test fun chipLabels() {
        val base = CaptureRecord(id = cap, zipPath = "")
        assertEquals("识别物体", objectsChipLabel(base))
        assertEquals("排队中", objectsChipLabel(base.copy(objectsState = "queued")))
        assertEquals("识别物体 (合并) 60%", objectsChipLabel(base.copy(objectsState = "running", objectsProgress = 0.6f, objectsMessage = "识别物体 (合并)")))
        assertEquals("识别物体 7%", objectsChipLabel(base.copy(objectsState = "running", objectsProgress = 0.07f, objectsMessage = null)))
        assertEquals("物体 (0)", objectsChipLabel(base.copy(objectsState = "done", objectsCount = 0)))
        assertEquals("重试识别", objectsChipLabel(base.copy(objectsState = "failed")))
        assertNull(objectsFailureText(base))
    }

    @Test fun eachUnpackBumpsTheVersionSoTheViewerReloads() = runTest {
        val vm = vm()
        assertEquals(0, rec().objectsVersion)
        api.objectsStatuses.add(ObjectsStatus("done", 1f, "完成", 1))
        vm.start(room, cap); advanceUntilIdle()
        assertEquals(1, rec().objectsVersion)
        api.objectsZip = fakeZip(objectsJson(count = 2))
        api.objectsStatuses.add(ObjectsStatus("done", 1f, "完成", 2))
        vm.start(room, cap); advanceUntilIdle()
        assertEquals(2, rec().objectsVersion)
        assertEquals(rec().objectsPath, rec().objectsPath) // same directory, new version
    }

    @Test fun alreadyRunningOnServerAttachesInsteadOfFailing() = runTest {
        api.requestObjectsFailure = ApiException("正在识别", code = 409)
        api.objectsStatuses.addAll(listOf(ObjectsStatus("running", 0.5f, "识别物体 (检测)", 0), ObjectsStatus("done", 1f, "完成", 1)))
        vm().start(room, cap); runCurrent()
        assertEquals("running", rec().objectsState)
        advanceUntilIdle()
        assertEquals("done", rec().objectsState)
        assertEquals(listOf("j"), api.requestObjectsCalls)
    }

    @Test fun chipActions() {
        val base = CaptureRecord(id = cap, zipPath = "")
        assertEquals(ChipAction.START, objectsChipAction(base, hasTable = false))
        assertEquals(ChipAction.NONE, objectsChipAction(base.copy(objectsState = "queued"), hasTable = false))
        assertEquals(ChipAction.NONE, objectsChipAction(base.copy(objectsState = "running"), hasTable = false))
        // an older table stays reachable while a re-run is going and after it failed
        assertEquals(ChipAction.OPEN_LIST, objectsChipAction(base.copy(objectsState = "running"), hasTable = true))
        assertEquals(ChipAction.OPEN_LIST, objectsChipAction(base.copy(objectsState = "failed"), hasTable = true))
        assertEquals(ChipAction.START, objectsChipAction(base.copy(objectsState = "failed"), hasTable = false))
        assertEquals(ChipAction.OPEN_LIST, objectsChipAction(base.copy(objectsState = "done"), hasTable = true))
        assertEquals(ChipAction.START, objectsChipAction(base.copy(objectsState = "done"), hasTable = false))
        // the long-press menu offers a re-run whenever one is not already going
        assertTrue(objectsMenuOffersRerun(base.copy(objectsState = "done"), hasTable = true))
        assertTrue(objectsMenuOffersRerun(base.copy(objectsState = "failed"), hasTable = true))
        assertFalse(objectsMenuOffersRerun(base.copy(objectsState = "running"), hasTable = true))
        assertFalse(objectsMenuOffersRerun(base, hasTable = false))
    }
}

@OptIn(ExperimentalCoroutinesApi::class)
class ObjectsRefreshOnEntryTest {
    @get:Rule val tmp = TemporaryFolder()

    private val api = FakeApi()
    private lateinit var repo: RoomRepository
    private lateinit var scenesDir: File
    private lateinit var room: String
    private val cap = "cap-20261107-120000-000"

    @Before fun setUp() {
        repo = RoomRepository(tmp.root)
        scenesDir = File(tmp.root, "rooms")
        room = repo.createRoom("办公室").id
        val scene = File(scenesDir, "$room/$cap/scene.splat").apply { parentFile!!.mkdirs(); writeBytes(ByteArray(64)) }
        repo.addCapture(room, CaptureRecord(id = cap, zipPath = "", jobId = "j", state = "done", scenePath = scene.path))
    }

    private fun TestScope.vm() = ObjectsViewModel(api, repo, scenesDir, poll = 3.seconds, scope = this)
    private fun rec() = repo.capture(room, cap)

    private fun zipWith(count: Int): ByteArray {
        val json = """{"version":3,"job_id":"j","frames_used":2,"gaussians":2,"objects":[""" +
            (1..count).joinToString(",") {
                """{"id":$it,"label":"chair","label_zh":"椅子","score":0.7,"views":2,"center":[0,0,0],
                   "bbox":{"min":[0,0,0],"max":[1,1,1]},"gaussian_count":1,"thumb":"thumbs/$it.jpg"}"""
            } + """],"relations":[]}"""
        val out = ByteArrayOutputStream()
        ZipOutputStream(out).use { z ->
            z.putNextEntry(ZipEntry("objects.json")); z.write(json.toByteArray()); z.closeEntry()
            z.putNextEntry(ZipEntry("objects.bin")); z.write(byteArrayOf(1, 0, 0, 0)); z.closeEntry()
        }
        return out.toByteArray()
    }

    /** The server re-ran recognition on its own (new code): entering the viewer fetches the newer table. */
    @Test fun entryDownloadsANewerServerTableWithoutRerunning() = runTest {
        val vm = vm()
        api.objectsZip = zipWith(1)
        api.objectsStatuses.add(ObjectsStatus("done", 1f, "完成", 1, updatedAt = 100.0))
        vm.start(room, cap); advanceUntilIdle()
        assertEquals(1, rec().objectsCount)
        assertEquals(100.0, rec().objectsUpdatedAt, 0.0)
        val version = rec().objectsVersion
        // same table on the server: nothing happens
        api.objectsStatuses.add(ObjectsStatus("done", 1f, "完成", 1, updatedAt = 100.0))
        vm.resume(room, cap); advanceUntilIdle()
        assertEquals(version, rec().objectsVersion)
        // newer table: downloaded on entry, no POST
        api.objectsZip = zipWith(41)
        api.objectsStatuses.add(ObjectsStatus("done", 1f, "完成", 41, updatedAt = 200.0))
        vm.resume(room, cap); advanceUntilIdle()
        assertEquals(listOf("j"), api.requestObjectsCalls)
        assertEquals(41, rec().objectsCount)
        assertEquals(version + 1, rec().objectsVersion)
        assertEquals(200.0, rec().objectsUpdatedAt, 0.0)
        assertEquals("done", rec().objectsState)
    }

    /** A record that never fetched a table also picks one up on entry; network trouble is silent. */
    @Test fun entryIsSilentOnNetworkTroubleAndFetchesForARecordWithoutTable() = runTest {
        val vm = vm()
        api.jobThrow = ApiException("连不上计算端，请检查 Wi-Fi 和地址")
        vm.resume(room, cap); advanceUntilIdle()
        assertEquals("none", rec().objectsState)
        assertNull(rec().objectsPath)
        api.objectsZip = zipWith(2)
        api.objectsStatuses.add(ObjectsStatus("done", 1f, "完成", 2, updatedAt = 50.0))
        vm.resume(room, cap); advanceUntilIdle()
        assertEquals("done", rec().objectsState)
        assertEquals(2, rec().objectsCount)
        assertTrue(api.requestObjectsCalls.isEmpty())
    }
}
