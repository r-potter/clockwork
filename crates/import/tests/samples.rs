//! The Khronos glTF sample models, imported with snapshots of their scenes
//! and reports (R14 in design 0004).
//!
//! The models are fetched by `cargo xtask samples` into `target/samples/`,
//! not checked in, so each test is ignored unless asked for: `cargo xtask
//! check --samples` runs them, as CI does. Run without the models, they fail,
//! saying how to fetch them, rather than passing.

#[path = "samples/sample_path.rs"]
mod sample_path;

mod sample_tests {
    //! One test for each model, each snapshotting what [`summary`] writes.

    use std::fmt::Write as _;

    use clockwork_diagnostics::capture::TestSession;
    use clockwork_import::import_file;
    use insta::assert_snapshot;

    use crate::sample_path::sample;

    /// What's snapshotted for `model`: its imported scene's summary, from
    /// `Scene::describe`, then each issue in its import report, in order.
    ///
    /// # Panics
    ///
    /// Panics if the model isn't fetched, or doesn't import.
    fn summary(model: &str) -> String {
        let path = sample(model);
        let imported = import_file(&path)
            .unwrap_or_else(|error| panic!("{} didn't import: {error}", path.display()));
        let mut summary = imported.scene.describe();
        summary.push_str("report:\n");
        if imported.report.issues.is_empty() {
            summary.push_str("  (empty)\n");
        }
        for issue in &imported.report.issues {
            writeln!(summary, "  {issue}").expect("writing to a string doesn't fail");
        }
        summary
    }

    /// Declares a test for each model, named for it in snake case, which
    /// imports it and checks its snapshot.
    macro_rules! sample_tests {
        ($($test:ident: $model:literal,)*) => {
            $(
                #[doc = concat!("`", $model, "` imports, and matches its snapshot.")]
                #[test]
                #[ignore = "needs cargo xtask samples"]
                fn $test() {
                    let _session = TestSession::new();
                    assert_snapshot!(summary($model));
                }
            )*
        };
    }

    sample_tests! {
        r#box: "Box",
        box_textured: "BoxTextured",
        box_interleaved: "BoxInterleaved",
        box_vertex_colors: "BoxVertexColors",
        triangle_without_indices: "TriangleWithoutIndices",
        simple_sparse_accessor: "SimpleSparseAccessor",
        multi_uv_test: "MultiUVTest",
        texture_coordinate_test: "TextureCoordinateTest",
        texture_transform_test: "TextureTransformTest",
        alpha_blend_mode_test: "AlphaBlendModeTest",
        normal_tangent_test: "NormalTangentTest",
        normal_tangent_mirror_test: "NormalTangentMirrorTest",
        metal_rough_spheres: "MetalRoughSpheres",
        orientation_test: "OrientationTest",
        cameras: "Cameras",
        lights_punctual_lamp: "LightsPunctualLamp",
        damaged_helmet: "DamagedHelmet",
        sponza: "Sponza",
        flight_helmet: "FlightHelmet",
        sci_fi_helmet: "SciFiHelmet",
        water_bottle: "WaterBottle",
        lantern: "Lantern",
        corset: "Corset",
        antique_camera: "AntiqueCamera",
        boom_box: "BoomBox",
        suzanne: "Suzanne",
        avocado: "Avocado",
        virtual_city: "VirtualCity",
        cesium_milk_truck: "CesiumMilkTruck",
        a_beautiful_game: "ABeautifulGame",
        compare_base_color: "CompareBaseColor",
        compare_metallic: "CompareMetallic",
        compare_roughness: "CompareRoughness",
        compare_normal: "CompareNormal",
        compare_ambient_occlusion: "CompareAmbientOcclusion",
        compare_alpha_coverage: "CompareAlphaCoverage",
        metal_rough_spheres_no_textures: "MetalRoughSpheresNoTextures",
        emissive_strength_test: "EmissiveStrengthTest",
        directional_light: "DirectionalLight",
        point_light_intensity_test: "PointLightIntensityTest",
        playset_light_test: "PlaysetLightTest",
        texture_settings_test: "TextureSettingsTest",
        texture_encoding_test: "TextureEncodingTest",
        texture_linear_interpolation_test: "TextureLinearInterpolationTest",
        box_textured_non_power_of_two: "BoxTexturedNonPowerOfTwo",
        vertex_color_test: "VertexColorTest",
        two_sided_plane: "TwoSidedPlane",
        negative_scale_test: "NegativeScaleTest",
    }
}
