import os
import tempfile
import unittest
import gradio as gr

from app import build_app
from src.data.material_service import MaterialService, material_storage_scope
from src.data.user_storage_context import UserStorageContext
from src.ui.pages.materials import _resolve_material_dir, render_materials_page


class TestMaterialUserIsolation(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.user_a = {"is_authenticated": True, "user_id": "usr-mat-a01"}
        self.user_b = {"is_authenticated": True, "user_id": "usr-mat-b02"}
        self.guest_a = {"is_authenticated": False, "guest_session_id": "guest-mat1111"}
        self.guest_b = {"is_authenticated": False, "guest_session_id": "guest-mat2222"}

    def tearDown(self):
        self.tmpdir.cleanup()

    def _create_dummy_pdf(self, name="sample.pdf"):
        import pymupdf
        p = os.path.join(self.tmpdir.name, name)
        doc = pymupdf.open()
        page = doc.new_page()
        page.insert_text((72, 72), "StudyFlow Test Material Content for Isolation")
        doc.save(p)
        doc.close()
        return p

    def test_01_authenticated_users_materials_isolated_and_persisted(self):
        ctx_a = UserStorageContext.from_identity(self.user_a, base_data_dir=self.tmpdir.name)
        ctx_b = UserStorageContext.from_identity(self.user_b, base_data_dir=self.tmpdir.name)
        dir_a = ctx_a.get_path("materials", ensure_dir=True)
        dir_b = ctx_b.get_path("materials", ensure_dir=True)
        src_pdf = self._create_dummy_pdf("alice_notes.pdf")

        with material_storage_scope(dir_a):
            res = MaterialService.save_material(
                temp_file_path=src_pdf,
                subject="資安",
                teacher="王老師",
            )
            self.assertTrue(res["success"])
            mats_a = MaterialService.get_all_materials()
            self.assertEqual(len(mats_a), 1)
            mat_id = mats_a[0]["material_id"]

        # 使用者 B 看不到且無法以 mat_id 讀取或刪除使用者 A 的教材
        with material_storage_scope(dir_b):
            self.assertEqual(len(MaterialService.get_all_materials()), 0)
            self.assertIsNone(MaterialService.get_material_by_id(mat_id))

        # 使用者 A 重新登入後仍可讀取自己的教材
        ctx_a2 = UserStorageContext.from_identity(self.user_a, base_data_dir=self.tmpdir.name)
        with material_storage_scope(ctx_a2.get_path("materials", ensure_dir=True)):
            mats = MaterialService.get_all_materials()
            self.assertEqual(len(mats), 1)
            self.assertEqual(mats[0]["material_id"], mat_id)

    def test_02_guests_materials_isolated(self):
        dir_ga = UserStorageContext.from_identity(self.guest_a, base_data_dir=self.tmpdir.name).get_path(
            "materials", ensure_dir=True
        )
        dir_gb = UserStorageContext.from_identity(self.guest_b, base_data_dir=self.tmpdir.name).get_path(
            "materials", ensure_dir=True
        )
        src_pdf = self._create_dummy_pdf("guest_a.pdf")

        with material_storage_scope(dir_ga):
            res = MaterialService.save_material(temp_file_path=src_pdf, subject="網程")
            self.assertTrue(res["success"])
            self.assertEqual(len(MaterialService.get_all_materials()), 1)

        with material_storage_scope(dir_gb):
            self.assertEqual(len(MaterialService.get_all_materials()), 0)

    def test_03_materials_page_and_build_app_wiring(self):
        self.assertIsNone(_resolve_material_dir(None))
        with gr.Blocks():
            st = gr.State(value=self.user_a)
            container = render_materials_page(auth_identity_state=st)
            self.assertIsNotNone(container)
        blocks = build_app()
        self.assertIsNotNone(blocks)


if __name__ == "__main__":
    unittest.main()
