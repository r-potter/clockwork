//! Meshes (design 0004, "Importing a glTF file", R5, R6): each glTF
//! primitive as a [`Submesh`] of indexed triangles, converted with no I/O
//! from the buffers already read.

use clockwork_scene::{Aabb, MaterialId, Mesh, Submesh, UvTransform, Vertices};
use glam::{Vec2, Vec3, Vec4};
use gltf::Semantic;
use gltf::accessor::{Accessor, Dimensions};
use gltf::mesh::Mode;

use crate::accessors::{COLOR, FLOAT_VEC3, FLOAT_VEC4, INDEX, UV, accessor_problem};
use crate::geometry::{
    fan_to_list, first_index_out_of_range, sequential_indices, strip_to_list, with_flat_normals,
    with_tangents,
};
use crate::materials::SceneMaterials;
use crate::unused::STATIC_SCENES;
use crate::{GeneratedData, ImportIssue, ImportReport, IssueKind, SkippedFeature};

/// Converts `mesh`, whose buffers' bytes are `buffers`, with each submesh
/// shaded with its primitive's material from `materials`. A primitive that
/// can't be converted is skipped and reported, so the mesh may have no
/// submeshes, and its material isn't converted.
pub(crate) fn convert_mesh(
    mesh: &gltf::Mesh<'_>,
    buffers: &[Vec<u8>],
    materials: &mut SceneMaterials<'_>,
    report: &mut ImportReport,
) -> Mesh {
    let submeshes = mesh
        .primitives()
        .filter_map(|primitive| {
            let location = format!("/meshes/{}/primitives/{}", mesh.index(), primitive.index());
            let material = || {
                let id = materials.id(&primitive.material(), report);
                (id, materials.normal_uvs(id))
            };
            match convert_primitive(&primitive, buffers, material) {
                Ok(ConvertedPrimitive {
                    submesh,
                    generated,
                    skipped,
                }) => {
                    let uv_sets = submesh.vertices.uvs.len();
                    let missing_uv_sets = materials
                        .uv_sets(submesh.material)
                        .iter()
                        .filter(|&&(_, uv_set)| {
                            usize::try_from(uv_set).is_ok_and(|set| set >= uv_sets)
                        })
                        .map(|&(path, uv_set)| {
                            let feature = SkippedFeature::MaterialTexture {
                                path: path.to_owned(),
                            };
                            // A normal map has no constant to fall back on,
                            // so the submesh is shaded without it.
                            let effect = if path == "normalTexture" {
                                "the submesh is shaded without its normal map, and has no \
                                 tangents"
                            } else {
                                "the inputs that read it use their constants on this submesh"
                            };
                            let reason =
                                format!("since the submesh has no TEXCOORD_{uv_set}, so {effect}");
                            (feature, reason)
                        });
                    let skipped = unused_parts(&primitive)
                        .into_iter()
                        .chain(missing_uv_sets)
                        .chain(skipped);
                    for (feature, reason) in skipped {
                        report.issues.push(ImportIssue {
                            location: location.clone(),
                            name: None,
                            kind: IssueKind::Skipped { feature, reason },
                        });
                    }
                    for data in generated {
                        report.issues.push(ImportIssue {
                            location: location.clone(),
                            name: None,
                            kind: IssueKind::Generated { data },
                        });
                    }
                    Some(submesh)
                }
                Err(reason) => {
                    report.issues.push(ImportIssue {
                        location,
                        name: None,
                        kind: IssueKind::Skipped {
                            feature: SkippedFeature::Primitive,
                            reason,
                        },
                    });
                    None
                }
            }
        })
        .collect();
    Mesh {
        name: mesh.name().map(str::to_owned),
        submeshes,
    }
}

/// The parts of `primitive` that its submesh leaves out, each with why,
/// written to follow a comma: the attributes the engine doesn't use, and
/// its morph targets. Whether its `TANGENT` is used depends on its
/// material, so [`convert_primitive`] reports it.
fn unused_parts(primitive: &gltf::Primitive<'_>) -> Vec<(SkippedFeature, String)> {
    let uv_sets = u32::try_from(uv_set_accessors(primitive).len()).expect("it's small");
    let mut parts: Vec<(SkippedFeature, String)> = primitive
        .attributes()
        .filter_map(|(semantic, _)| {
            let reason = match &semantic {
                Semantic::Positions
                | Semantic::Normals
                | Semantic::Tangents
                | Semantic::Colors(0) => return None,
                Semantic::TexCoords(set) if *set < uv_sets => return None,
                Semantic::TexCoords(_) => format!(
                    "since there's no TEXCOORD_{uv_sets}, and glTF numbers UV sets without gaps"
                ),
                Semantic::Colors(_) => "since only COLOR_0 is used".to_owned(),
                Semantic::Joints(_) | Semantic::Weights(_) => {
                    "since skins aren't imported".to_owned()
                }
                Semantic::Extras(_) => "since the engine doesn't use it".to_owned(),
            };
            let name = semantic.to_string();
            Some((SkippedFeature::Attribute { name }, reason))
        })
        .collect();
    if primitive.morph_targets().next().is_some() {
        parts.push((SkippedFeature::MorphTargets, STATIC_SCENES.to_owned()));
    }
    parts
}

/// The accessors of the UV sets `primitive`'s submesh keeps: `TEXCOORD_0`
/// onwards, up to the first gap in the numbering, which glTF doesn't allow.
fn uv_set_accessors<'a>(primitive: &gltf::Primitive<'a>) -> Vec<gltf::Accessor<'a>> {
    let mut accessors = Vec::new();
    while let Some(uv) = primitive.get(&Semantic::TexCoords(
        u32::try_from(accessors.len()).expect("it's small"),
    )) {
        accessors.push(uv);
    }
    accessors
}

/// A primitive converted to a submesh, with what converting it generated
/// and left out.
struct ConvertedPrimitive {
    /// The submesh.
    submesh: Submesh,
    /// What was generated, in order.
    generated: Vec<GeneratedData>,
    /// What was left out of the submesh, each with why, written to follow
    /// a comma.
    skipped: Vec<(SkippedFeature, String)>,
}

/// Converts `primitive` to a submesh of indexed triangles (R5), with flat
/// normals if it has none (R6), which are returned as generated. If its
/// material has a normal texture, the submesh keeps the primitive's
/// tangents, or gets MikkTSpace tangents, returned as generated, if it has
/// none it can keep (R6). A `TANGENT` the submesh doesn't keep is returned
/// as skipped. A submesh without the UV set the normal texture reads gets
/// no tangents, and [`convert_mesh`] reports the normal texture as skipped
/// for it, as it does any texture read at a UV set the submesh lacks. Its material's ID,
/// and the UV set and transform of its normal texture, if any, are asked
/// of `material` only once it's converted, so a skipped primitive's
/// material isn't converted.
///
/// # Errors
///
/// Returns why the primitive is skipped, written to follow a comma: it's
/// points or lines, it has no `POSITION`, an accessor can't be read, its
/// attributes' counts differ, it has more vertices than 32-bit indices can
/// reach, an index is out of range, its indices aren't a whole number of
/// triangles, it has no triangles, or a value isn't finite.
fn convert_primitive(
    primitive: &gltf::Primitive<'_>,
    buffers: &[Vec<u8>],
    material: impl FnOnce() -> (MaterialId, Option<(u32, Option<UvTransform>)>),
) -> Result<ConvertedPrimitive, String> {
    let mode = primitive.mode();
    if !matches!(
        mode,
        Mode::Triangles | Mode::TriangleStrip | Mode::TriangleFan
    ) {
        return Err("since points and lines aren't drawn".to_owned());
    }
    let position = primitive
        .get(&Semantic::Positions)
        .ok_or_else(|| "since it has no POSITION".to_owned())?;
    let normal = primitive.get(&Semantic::Normals);
    let color = primitive.get(&Semantic::Colors(0));
    let uv_accessors = uv_set_accessors(primitive);

    // The `gltf` crate's reader panics on accessors it can't read, so each
    // is checked before it's read.
    let mut attributes = vec![
        ("POSITION".to_owned(), Some(position.clone()), FLOAT_VEC3),
        ("NORMAL".to_owned(), normal.clone(), FLOAT_VEC3),
        ("COLOR_0".to_owned(), color.clone(), COLOR),
    ];
    for (set, uv) in uv_accessors.iter().enumerate() {
        attributes.push((format!("TEXCOORD_{set}"), Some(uv.clone()), UV));
    }
    let index_check = ("index accessor".to_owned(), primitive.indices(), INDEX);
    for (name, accessor, kinds) in attributes.iter().chain([&index_check]) {
        if let Some(accessor) = accessor
            && let Some(problem) = accessor_problem(accessor, kinds, buffers)
        {
            return Err(format!(
                "since its {name}, /accessors/{}, {problem}",
                accessor.index()
            ));
        }
    }
    // An accessor with no data is all zeros, as glTF defines it, so
    // positions or indices with none draw nothing.
    for (name, accessor) in [
        ("POSITION", Some(position.clone())),
        ("index accessor", primitive.indices()),
    ] {
        if let Some(accessor) = accessor
            && is_all_zeros(&accessor)
        {
            return Err(format!(
                "since its {name}, /accessors/{}, has no data, so it's all zeros and draws nothing",
                accessor.index()
            ));
        }
    }
    // Counted before anything's read. An accessor with only a sparse
    // substitution has a count no buffer view bounds, so the positions are
    // bounded by what 32-bit indices can reach, the other attributes by the
    // positions, and every read by the memory it can reserve.
    let count = position.count();
    let vertex_count = u32::try_from(count).map_err(|_| {
        format!("since its {count} vertices are more than 32-bit indices can reach")
    })?;
    for (name, accessor, _) in &attributes {
        if let Some(accessor) = accessor
            && accessor.count() != count
        {
            return Err(format!(
                "since its {name} has {} values, but its POSITION has {count}",
                accessor.count()
            ));
        }
    }

    let reader = primitive.reader(|buffer| buffers.get(buffer.index()).map(Vec::as_slice));
    let positions = values(
        "POSITION",
        &position,
        Vec3::ZERO,
        reader.read_positions().map(|values| values.map(Vec3::from)),
    )?;
    // A NORMAL with no data is all zeros, which aren't directions, so the
    // primitive gets flat normals, as if it had none.
    let normals = match &normal {
        Some(normal) if !is_all_zeros(normal) => values(
            "NORMAL",
            normal,
            Vec3::ZERO,
            reader.read_normals().map(|values| values.map(Vec3::from)),
        )?,
        _ => Vec::new(),
    };
    let mut uvs = Vec::new();
    for (set, uv) in uv_accessors.iter().enumerate() {
        let set_index = u32::try_from(set).expect("it's small");
        uvs.push(values(
            &format!("TEXCOORD_{set}"),
            uv,
            Vec2::ZERO,
            reader
                .read_tex_coords(set_index)
                .map(|values| values.into_f32().map(Vec2::from)),
        )?);
    }
    let colors = match &color {
        Some(color) => Some(values(
            "COLOR_0",
            color,
            // An RGB colour's alpha is 1, even where it's all zeros.
            if color.dimensions() == Dimensions::Vec3 {
                Vec4::W
            } else {
                Vec4::ZERO
            },
            reader
                .read_colors(0)
                .map(|values| values.into_rgba_f32().map(Vec4::from)),
        )?),
        None => None,
    };
    let indices: Vec<u32> = match primitive.indices() {
        Some(indices) => values(
            "index accessor",
            &indices,
            0,
            reader.read_indices().map(|values| values.into_u32()),
        )?,
        None => sequential_indices(vertex_count),
    };

    if let Some((position, index)) = first_index_out_of_range(&indices, count) {
        return Err(format!(
            "since its index {position} is {index}, and it has {count} vertices"
        ));
    }
    let indices = match mode {
        Mode::TriangleStrip => strip_to_list(&indices),
        Mode::TriangleFan => fan_to_list(&indices),
        _ if indices.len().is_multiple_of(3) => indices,
        _ => {
            return Err(format!(
                "since its {} indices aren't a whole number of triangles",
                indices.len()
            ));
        }
    };
    if indices.is_empty() {
        return Err("since it has no triangles".to_owned());
    }
    let bounds = Aabb::from_points(positions.iter().copied())
        .ok_or_else(|| "since a POSITION isn't finite".to_owned())?;
    if !normals.iter().all(|normal| normal.is_finite()) {
        return Err("since a NORMAL isn't finite".to_owned());
    }
    for (set, uvs) in uvs.iter().enumerate() {
        if !uvs.iter().all(|uv| uv.is_finite()) {
            return Err(format!("since a TEXCOORD_{set} isn't finite"));
        }
    }
    if let Some(colors) = &colors
        && !colors.iter().all(|color| color.is_finite())
    {
        return Err("since a COLOR_0 isn't finite".to_owned());
    }

    let (material, normal_uvs) = material();
    let mut generated = Vec::new();
    let mut skipped = Vec::new();
    // A submesh without the normal texture's UV set is shaded without it,
    // so it needs no tangents.
    let has_normal_texture = normal_uvs.is_some();
    let normal_uvs = normal_uvs.and_then(|(set, transform)| {
        let set = usize::try_from(set).ok()?;
        (set < uvs.len()).then_some((set, transform))
    });
    let tangent_feature = || SkippedFeature::Attribute {
        name: "TANGENT".to_owned(),
    };
    let mut tangents = None;
    if let Some(tangent) = primitive.get(&Semantic::Tangents) {
        if normal_uvs.is_some() {
            let read = || reader.read_tangents().map(|values| values.map(Vec4::from));
            match file_tangents(&tangent, !normals.is_empty(), count, buffers, read) {
                Ok(values) => tangents = Some(values),
                Err(reason) => skipped.push((
                    tangent_feature(),
                    format!("{reason}, so tangents are generated"),
                )),
            }
        } else {
            let reason = if has_normal_texture {
                "since its material's normal map isn't used on this submesh"
            } else {
                "since its material has no normal map to use it with"
            };
            skipped.push((tangent_feature(), reason.to_owned()));
        }
    }

    let vertices = Vertices {
        positions,
        normals,
        tangents,
        uvs,
        colors,
    };
    let (mut vertices, mut indices) = (vertices, indices);
    if vertices.normals.is_empty() {
        (vertices, indices) = with_flat_normals(&vertices, &indices);
        generated.push(GeneratedData::FlatNormals);
    }
    if let Some((set, transform)) = normal_uvs
        && vertices.tangents.is_none()
    {
        (vertices, indices) = with_tangents(&vertices, &indices, set, transform.as_ref());
        generated.push(GeneratedData::Tangents);
    }
    let submesh = Submesh {
        vertices,
        indices,
        material,
        double_sided: primitive.material().double_sided(),
        bounds,
    };
    Ok(ConvertedPrimitive {
        submesh,
        generated,
        skipped,
    })
}

/// The values of a primitive's `TANGENT`, `accessor`, which the reader
/// gives as `read`, if the submesh can keep them: the primitive must have
/// normals, as glTF says to ignore tangents without them, and the values
/// must be readable, `count` of them, as the primitive has vertices,
/// finite, with a direction, and with a `w` of ±1, as glTF requires. Each
/// `w` is made exactly ±1, and the directions are kept as they are.
///
/// # Errors
///
/// Returns why they're skipped, written to follow a comma.
fn file_tangents<I: Iterator<Item = Vec4>>(
    accessor: &Accessor<'_>,
    has_normals: bool,
    count: usize,
    buffers: &[Vec<u8>],
    read: impl FnOnce() -> Option<I>,
) -> Result<Vec<Vec4>, String> {
    if !has_normals {
        return Err(
            "since the primitive has no NORMAL, and glTF says to ignore TANGENT without one"
                .to_owned(),
        );
    }
    let index = accessor.index();
    if is_all_zeros(accessor) {
        return Err(format!(
            "since /accessors/{index} has no data, so it's all zeros, which aren't directions"
        ));
    }
    if let Some(problem) = accessor_problem(accessor, FLOAT_VEC4, buffers) {
        return Err(format!("since /accessors/{index} {problem}"));
    }
    if accessor.count() != count {
        return Err(format!(
            "since it has {} values, but POSITION has {count}",
            accessor.count()
        ));
    }
    let tangents = values("TANGENT", accessor, Vec4::ZERO, read())?;
    if !tangents.iter().all(|tangent| tangent.is_finite()) {
        return Err("since a value isn't finite".to_owned());
    }
    // A zero direction or a `w` of 0 leaves a normal map with no tangent or
    // no bitangent to shade with. A `w` a rounding away from ±1 is taken as
    // its sign, so the renderer can rely on ±1.
    if tangents
        .iter()
        .any(|tangent| tangent.truncate() == Vec3::ZERO)
    {
        return Err("since a tangent has no direction".to_owned());
    }
    if tangents
        .iter()
        .any(|tangent| (tangent.w.abs() - 1.0).abs() > W_TOLERANCE)
    {
        return Err("since a w isn't ±1, as glTF requires".to_owned());
    }
    Ok(tangents
        .into_iter()
        .map(|tangent| tangent.with_w(tangent.w.signum()))
        .collect())
}

/// How far a file's tangent's `w` may be from ±1, as a writer's rounding
/// might put it, and still be taken as its sign.
const W_TOLERANCE: f32 = 1e-3;

/// Whether `accessor` has no data, neither a buffer view nor a sparse
/// substitution, which glTF defines as all zeros, and which the `gltf`
/// crate's reader doesn't read.
fn is_all_zeros(accessor: &Accessor<'_>) -> bool {
    accessor.view().is_none() && accessor.sparse().is_none()
}

/// The values of `accessor`, the primitive's `name`, which the reader gives
/// as `read`, or `zero` for each if it has no data.
///
/// # Errors
///
/// Returns why the primitive is skipped if the reader can't read them,
/// since their buffer view reaches past the end of its buffer, or if there
/// isn't the memory to hold them.
fn values<T: Clone>(
    name: &str,
    accessor: &Accessor<'_>,
    zero: T,
    read: Option<impl Iterator<Item = T>>,
) -> Result<Vec<T>, String> {
    let count = accessor.count();
    let mut values = Vec::new();
    values
        .try_reserve_exact(count)
        .map_err(|_| format!("since there isn't the memory for its {name}'s {count} values"))?;
    if is_all_zeros(accessor) {
        values.resize(count, zero);
    } else {
        values.extend(
            read.ok_or_else(|| format!("since its {name} reaches past the end of its buffer"))?,
        );
    }
    Ok(values)
}

#[cfg(test)]
mod tests {
    use clockwork_assets::{AssetPath, MemorySource};
    use clockwork_scene::MeshId;
    use serde_json::{Value, json};

    use super::*;
    use crate::gltf_builder::GltfBuilder;
    use crate::materials::gltf_default_material;
    use crate::{ImportError, ImportedScene, import};

    /// glTF's `componentType` for `FLOAT`.
    const FLOAT: u32 = 5126;
    /// glTF's `componentType` for `UNSIGNED_BYTE`.
    const UNSIGNED_BYTE: u32 = 5121;
    /// glTF's `componentType` for `UNSIGNED_SHORT`.
    const UNSIGNED_SHORT: u32 = 5123;
    /// glTF's `componentType` for `UNSIGNED_INT`.
    const UNSIGNED_INT: u32 = 5125;

    /// A unit square's corners, counter-clockwise from +Z.
    const QUAD: [[f32; 3]; 4] = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
    ];

    /// A builder with `QUAD`'s positions, and normals facing +Z, and their
    /// accessors' indices.
    fn quad() -> (GltfBuilder, usize, usize) {
        let mut gltf = GltfBuilder::new();
        let position = gltf.positions(&QUAD);
        let normal = gltf.accessor(&[[0.0_f32, 0.0, 1.0]; 4], FLOAT, "VEC3");
        (gltf, position, normal)
    }

    /// Imports `gltf` with one mesh of `primitives`, placed at the scene's
    /// one node.
    fn import_mesh(
        gltf: &mut GltfBuilder,
        primitives: Value,
    ) -> Result<ImportedScene, ImportError> {
        gltf.push("meshes", json!({ "primitives": primitives }));
        gltf.set("nodes", json!([{ "mesh": 0 }]));
        gltf.set("scenes", json!([{ "nodes": [0] }]));
        let path = AssetPath::new("mesh.gltf").expect("it's a valid path");
        let mut source = MemorySource::default();
        source.insert(path.clone(), gltf.gltf());
        import(&source, &path)
    }

    /// Adds an accessor of `count` values with no buffer view, so nothing
    /// bounds its count, and a sparse substitution of `value`, a value of
    /// glTF's `kind` with components of `component_type`, at index 0, and
    /// returns its index.
    fn sparse_only<T: bytemuck::NoUninit>(
        gltf: &mut GltfBuilder,
        value: &[T],
        component_type: u32,
        kind: &str,
        count: u64,
    ) -> usize {
        let indices = gltf.data_uri_buffer(&[0]);
        let indices = gltf.buffer_view(indices, 1);
        let bytes: &[u8] = bytemuck::cast_slice(value);
        let values = gltf.data_uri_buffer(bytes);
        let values = gltf.buffer_view(values, bytes.len());
        gltf.push(
            "accessors",
            json!({
                "componentType": component_type,
                "count": count,
                "type": kind,
                "sparse": {
                    "count": 1,
                    "indices": { "bufferView": indices, "componentType": UNSIGNED_BYTE },
                    "values": { "bufferView": values },
                },
            }),
        )
    }

    /// Each issue's text.
    fn issues(imported: &ImportedScene) -> Vec<String> {
        let issues = &imported.report.issues;
        issues.iter().map(ToString::to_string).collect()
    }

    /// Each value as a `Vec3`.
    fn vec3s(values: &[[f32; 3]]) -> Vec<Vec3> {
        values.iter().copied().map(Vec3::from).collect()
    }

    /// A primitive's attributes become its submesh's vertices, with
    /// normalised integers as floats, and it's shaded with glTF's default
    /// material (R5).
    #[test]
    fn primitives_become_submeshes() {
        let (mut gltf, position, normal) = quad();
        let uv = gltf.normalised_accessor(
            &[[0_u16, 0], [65535, 0], [65535, 65535], [0, 65535]],
            UNSIGNED_SHORT,
            "VEC2",
        );
        let color = gltf.normalised_accessor(&[[255_u8, 0, 0, 255]; 4], UNSIGNED_BYTE, "VEC4");
        let indices = gltf.accessor(&[0_u16, 1, 2, 0, 2, 3], UNSIGNED_SHORT, "SCALAR");
        let imported = import_mesh(
            &mut gltf,
            json!([{
                "attributes": {
                    "POSITION": position, "NORMAL": normal, "TEXCOORD_0": uv, "COLOR_0": color,
                },
                "indices": indices,
            }]),
        )
        .unwrap_or_else(|error| panic!("{error}"));

        let scene = &imported.scene;
        assert_eq!(scene.nodes[0].mesh, Some(MeshId(0)));
        assert_eq!(scene.materials, [gltf_default_material()]);
        let submesh = &scene.meshes[0].submeshes[0];
        assert_eq!(submesh.vertices.positions, vec3s(&QUAD));
        assert_eq!(submesh.vertices.normals, [Vec3::Z; 4]);
        assert_eq!(
            submesh.vertices.uvs,
            [[Vec2::ZERO, Vec2::X, Vec2::ONE, Vec2::Y]]
        );
        assert_eq!(
            submesh.vertices.colors,
            Some(vec![Vec4::new(1.0, 0.0, 0.0, 1.0); 4])
        );
        assert_eq!(submesh.vertices.tangents, None);
        assert_eq!(submesh.indices, [0, 1, 2, 0, 2, 3]);
        assert_eq!(submesh.material, MaterialId(0));
        assert!(!submesh.double_sided);
        assert_eq!(
            submesh.bounds,
            Aabb {
                min: Vec3::ZERO,
                max: Vec3::new(1.0, 1.0, 0.0)
            }
        );
        assert!(imported.report.issues.is_empty());
    }

    /// Strips and fans become lists, a primitive without indices gets them,
    /// indices of each width are read, and points and lines are skipped
    /// and reported (R5).
    #[test]
    fn each_mode_becomes_a_list() {
        let (mut gltf, position, normal) = quad();
        let bytes = gltf.accessor(&[0_u8, 1, 2, 3], UNSIGNED_BYTE, "SCALAR");
        let words = gltf.accessor(&[0_u32, 2, 3], UNSIGNED_INT, "SCALAR");
        let attributes = json!({ "POSITION": position, "NORMAL": normal });
        let imported = import_mesh(
            &mut gltf,
            json!([
                { "attributes": attributes, "mode": 5 },
                { "attributes": attributes, "mode": 6, "indices": bytes },
                { "attributes": attributes, "mode": 4, "indices": words },
                { "attributes": attributes, "mode": 0 },
                { "attributes": attributes, "mode": 1 },
            ]),
        )
        .unwrap_or_else(|error| panic!("{error}"));
        let indices: Vec<&[u32]> = imported.scene.meshes[0]
            .submeshes
            .iter()
            .map(|submesh| submesh.indices.as_slice())
            .collect();
        assert_eq!(
            indices,
            [&[0, 1, 2, 1, 3, 2][..], &[1, 2, 0, 2, 3, 0], &[0, 2, 3]]
        );
        assert_eq!(
            issues(&imported),
            [
                "/meshes/0/primitives/3: skipped primitive, since points and lines aren't drawn",
                "/meshes/0/primitives/4: skipped primitive, since points and lines aren't drawn",
            ]
        );
    }

    /// The attributes the engine doesn't use, and morph targets, are
    /// reported as skipped, and the rest of the primitive is imported,
    /// including an application's own `_NAME` attribute, which glTF
    /// allows (R12).
    #[test]
    fn unused_attributes_are_reported() {
        let (mut gltf, position, normal) = quad();
        let uv = gltf.accessor(&[[0.0_f32, 0.0]; 4], FLOAT, "VEC2");
        let tangent = gltf.accessor(&[[1.0_f32, 0.0, 0.0, 1.0]; 4], FLOAT, "VEC4");
        let joints = gltf.accessor(&[[0_u8; 4]; 4], UNSIGNED_BYTE, "VEC4");
        let weights = gltf.accessor(&[[1.0_f32, 0.0, 0.0, 0.0]; 4], FLOAT, "VEC4");
        let imported = import_mesh(
            &mut gltf,
            json!([{
                "attributes": {
                    "POSITION": position,
                    "NORMAL": normal,
                    "TANGENT": tangent,
                    "TEXCOORD_0": uv,
                    "TEXCOORD_1": uv,
                    "TEXCOORD_3": uv,
                    "COLOR_1": tangent,
                    "JOINTS_0": joints,
                    "WEIGHTS_0": weights,
                    "_BATCHID": uv,
                },
                "targets": [{ "NORMAL": normal }],
                "mode": 6,
            }]),
        )
        .unwrap_or_else(|error| panic!("{error}"));
        let submesh = &imported.scene.meshes[0].submeshes[0];
        assert_eq!(submesh.vertices.uvs.len(), 2);
        assert_eq!(submesh.vertices.colors, None);
        let location = "/meshes/0/primitives/0: skipped";
        assert_eq!(
            issues(&imported),
            [
                format!("{location} attribute _BATCHID, since the engine doesn't use it"),
                format!("{location} attribute COLOR_1, since only COLOR_0 is used"),
                format!(
                    "{location} attribute TEXCOORD_3, since there's no TEXCOORD_2, and glTF numbers UV sets without gaps"
                ),
                format!("{location} attribute JOINTS_0, since skins aren't imported"),
                format!("{location} attribute WEIGHTS_0, since skins aren't imported"),
                format!("{location} morph targets, since scenes are static until the ECS"),
                format!(
                    "{location} attribute TANGENT, since its material has no normal map to use it with"
                ),
            ]
        );
    }

    /// A texture read at a UV set a submesh doesn't have is reported at
    /// the primitive, and the material, which a submesh with the UV set
    /// shares, keeps it (R8, R12).
    #[test]
    fn textures_without_uvs_are_reported() {
        let (mut gltf, position, normal) = quad();
        let uv = gltf.accessor(&[[0.0_f32, 0.0]; 4], FLOAT, "VEC2");
        let image = gltf.white_image();
        let texture = gltf.texture(image);
        gltf.set(
            "materials",
            json!([{
                "pbrMetallicRoughness": { "baseColorTexture": { "index": texture, "texCoord": 1 } },
                "emissiveTexture": { "index": texture },
            }]),
        );
        let imported = import_mesh(
            &mut gltf,
            json!([
                { "attributes": { "POSITION": position, "NORMAL": normal, "TEXCOORD_0": uv }, "material": 0, "mode": 6 },
                {
                    "attributes": {
                        "POSITION": position, "NORMAL": normal, "TEXCOORD_0": uv, "TEXCOORD_1": uv,
                    },
                    "material": 0, "mode": 6,
                },
            ]),
        )
        .unwrap_or_else(|error| panic!("{error}"));
        let material = &imported.scene.materials[0];
        assert!(material.diffuse_color.texture.is_some());
        assert_eq!(
            issues(&imported),
            [
                "/meshes/0/primitives/0: skipped material's pbrMetallicRoughness/baseColorTexture, \
                 since the submesh has no TEXCOORD_1, so the inputs that read it use their \
                 constants on this submesh"
            ]
        );
    }

    /// A primitive without normals gets flat normals, which are reported
    /// as generated (R6).
    #[test]
    fn flat_normals_are_generated() {
        let mut gltf = GltfBuilder::new();
        let position = gltf.positions(&QUAD);
        let imported = import_mesh(
            &mut gltf,
            json!([{ "attributes": { "POSITION": position }, "mode": 6 }]),
        )
        .unwrap_or_else(|error| panic!("{error}"));
        let submesh = &imported.scene.meshes[0].submeshes[0];
        assert_eq!(submesh.vertices.normals, [Vec3::Z; 4]);
        assert_eq!(submesh.indices, [0, 1, 2, 1, 3, 2]);
        assert_eq!(
            issues(&imported),
            ["/meshes/0/primitives/0: generated flat normals"]
        );
    }

    /// A submesh whose material's normal texture can't be read is shaded
    /// without it, so it gets no tangents, whether or not it has the UV set
    /// the texture reads, and only the image is reported (R6, R8).
    #[test]
    fn unreadable_normal_textures_give_no_tangents() {
        let (mut gltf, position, normal) = quad();
        let uv = gltf.accessor(&[[0.0_f32, 0.0]; 4], FLOAT, "VEC2");
        let image = gltf.push("images", json!({ "uri": "missing.png" }));
        let texture = gltf.texture(image);
        gltf.push(
            "materials",
            json!({ "normalTexture": { "index": texture, "texCoord": 1 } }),
        );
        let imported = import_mesh(
            &mut gltf,
            json!([
                {
                    "attributes": {
                        "POSITION": position, "NORMAL": normal, "TEXCOORD_0": uv, "TEXCOORD_1": uv,
                    },
                    "material": 0,
                    "mode": 6,
                },
                {
                    "attributes": { "POSITION": position, "NORMAL": normal, "TEXCOORD_0": uv },
                    "material": 0,
                    "mode": 6,
                },
            ]),
        )
        .unwrap_or_else(|error| panic!("{error}"));
        let submeshes = &imported.scene.meshes[0].submeshes;
        assert_eq!(submeshes[0].vertices.tangents, None);
        assert_eq!(submeshes[1].vertices.tangents, None);
        assert_eq!(imported.scene.materials[0].normal, None);
        assert_eq!(
            issues(&imported),
            [
                "/images/0: skipped image, since missing.png in memory can't be read: entity not found"
            ]
        );
    }

    /// A submesh whose material has a normal texture gets MikkTSpace
    /// tangents from the UV set the texture reads, after flat normals if it
    /// has no normals, and both are reported as generated. One without that
    /// UV set gets none, and the normal texture is reported as skipped for
    /// it, though the material keeps it. A submesh whose material has no
    /// normal texture gets no tangents (R6).
    #[test]
    fn normal_mapped_submeshes_get_tangents() {
        let (mut gltf, position, normal) = quad();
        let uv = gltf.accessor(
            &[[0.0_f32, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
            FLOAT,
            "VEC2",
        );
        let image = gltf.white_image();
        let texture = gltf.texture(image);
        gltf.push(
            "materials",
            json!({ "normalTexture": { "index": texture, "texCoord": 1 } }),
        );
        let with_uvs = json!({ "TEXCOORD_0": uv, "TEXCOORD_1": uv, "POSITION": position });
        let imported = import_mesh(
            &mut gltf,
            json!([
                { "attributes": with_uvs, "material": 0, "mode": 6 },
                {
                    "attributes": { "POSITION": position, "NORMAL": normal, "TEXCOORD_0": uv },
                    "material": 0,
                    "mode": 6,
                },
                { "attributes": { "POSITION": position, "NORMAL": normal }, "mode": 6 },
            ]),
        )
        .unwrap_or_else(|error| panic!("{error}"));
        let submeshes = &imported.scene.meshes[0].submeshes;
        assert_eq!(submeshes[0].vertices.normals, [Vec3::Z; 4]);
        assert_eq!(
            submeshes[0].vertices.tangents,
            Some(vec![Vec4::new(1.0, 0.0, 0.0, 1.0); 4])
        );
        assert_eq!(submeshes[0].indices, [0, 1, 2, 1, 3, 2]);
        assert_eq!(submeshes[1].vertices.tangents, None);
        assert_eq!(submeshes[2].vertices.tangents, None);
        assert!(imported.scene.materials[0].normal.is_some());
        assert_eq!(
            issues(&imported),
            [
                "/meshes/0/primitives/0: generated flat normals",
                "/meshes/0/primitives/0: generated tangents",
                "/meshes/0/primitives/1: skipped material's normalTexture, since the submesh has \
                 no TEXCOORD_1, so the submesh is shaded without its normal map, and has no \
                 tangents",
            ]
        );
    }

    /// A normal-mapped submesh keeps its primitive's tangents, with each
    /// `w` a rounding away from ±1 made ±1. A `TANGENT` it can't keep,
    /// since the primitive has no normals, or it has no data, can't be
    /// read, has the wrong count, isn't finite, has a tangent with no
    /// direction, or has a `w` that isn't ±1, is reported as skipped, and
    /// tangents are generated in its place. One whose normal texture is
    /// skipped doesn't keep its `TANGENT` either (R6).
    #[test]
    fn file_tangents_are_kept() {
        let (mut gltf, position, normal) = quad();
        let uv = gltf.accessor(
            &[[0.0_f32, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
            FLOAT,
            "VEC2",
        );
        let file = [0.0_f32, 1.0, 0.0, -1.0];
        let tangent = gltf.accessor(&[file; 4], FLOAT, "VEC4");
        let no_data = gltf.push(
            "accessors",
            json!({ "componentType": FLOAT, "count": 4, "type": "VEC4" }),
        );
        let vec3 = gltf.accessor(&[[0.0_f32, 1.0, 0.0]; 4], FLOAT, "VEC3");
        let three = gltf.accessor(&[file; 3], FLOAT, "VEC4");
        let infinite = gltf.accessor(&[[f32::INFINITY, 0.0, 0.0, 1.0]; 4], FLOAT, "VEC4");
        let no_direction = gltf.accessor(&[[0.0_f32, 0.0, 0.0, 1.0]; 4], FLOAT, "VEC4");
        let zero_w = gltf.accessor(&[[0.0_f32, 1.0, 0.0, 0.0]; 4], FLOAT, "VEC4");
        let rounded = gltf.accessor(&[[0.0_f32, 1.0, 0.0, -0.9999]; 4], FLOAT, "VEC4");
        let image = gltf.white_image();
        let texture = gltf.texture(image);
        gltf.push(
            "materials",
            json!({ "normalTexture": { "index": texture } }),
        );
        gltf.push(
            "materials",
            json!({ "normalTexture": { "index": texture, "texCoord": 1 } }),
        );
        let primitive = |tangent: usize, has_normals: bool, material: usize| {
            let mut attributes =
                json!({ "POSITION": position, "TEXCOORD_0": uv, "TANGENT": tangent });
            if has_normals {
                attributes["NORMAL"] = json!(normal);
            }
            json!({ "attributes": attributes, "material": material, "mode": 6 })
        };
        let imported = import_mesh(
            &mut gltf,
            json!([
                primitive(tangent, true, 0),
                primitive(tangent, false, 0),
                primitive(no_data, true, 0),
                primitive(vec3, true, 0),
                primitive(three, true, 0),
                primitive(infinite, true, 0),
                primitive(tangent, true, 1),
                primitive(no_direction, true, 0),
                primitive(zero_w, true, 0),
                primitive(rounded, true, 0),
            ]),
        )
        .unwrap_or_else(|error| panic!("{error}"));
        let submeshes = &imported.scene.meshes[0].submeshes;
        assert_eq!(
            submeshes[0].vertices.tangents,
            Some(vec![Vec4::from(file); 4])
        );
        let generated = Some(vec![Vec4::new(1.0, 0.0, 0.0, 1.0); 4]);
        for submesh in &submeshes[1..6] {
            assert_eq!(submesh.vertices.tangents, generated);
        }
        assert_eq!(submeshes[6].vertices.tangents, None);
        for submesh in &submeshes[7..9] {
            assert_eq!(submesh.vertices.tangents, generated);
        }
        assert_eq!(
            submeshes[9].vertices.tangents,
            Some(vec![Vec4::from(file); 4])
        );
        let skipped = "skipped attribute TANGENT, since";
        let generated = "so tangents are generated";
        assert_eq!(
            issues(&imported),
            [
                format!(
                    "/meshes/0/primitives/1: {skipped} the primitive has no NORMAL, and glTF says to ignore TANGENT without one, {generated}"
                ),
                "/meshes/0/primitives/1: generated flat normals".to_owned(),
                "/meshes/0/primitives/1: generated tangents".to_owned(),
                format!(
                    "/meshes/0/primitives/2: {skipped} /accessors/{no_data} has no data, so it's all zeros, which aren't directions, {generated}"
                ),
                "/meshes/0/primitives/2: generated tangents".to_owned(),
                format!(
                    "/meshes/0/primitives/3: {skipped} /accessors/{vec3} is FLOAT VEC3, which glTF doesn't allow there, {generated}"
                ),
                "/meshes/0/primitives/3: generated tangents".to_owned(),
                format!(
                    "/meshes/0/primitives/4: {skipped} it has 3 values, but POSITION has 4, {generated}"
                ),
                "/meshes/0/primitives/4: generated tangents".to_owned(),
                format!("/meshes/0/primitives/5: {skipped} a value isn't finite, {generated}"),
                "/meshes/0/primitives/5: generated tangents".to_owned(),
                "/meshes/0/primitives/6: skipped material's normalTexture, since the submesh has no TEXCOORD_1, so the submesh is shaded without its normal map, and has no tangents".to_owned(),
                format!(
                    "/meshes/0/primitives/6: {skipped} its material's normal map isn't used on this submesh"
                ),
                format!("/meshes/0/primitives/7: {skipped} a tangent has no direction, {generated}"),
                "/meshes/0/primitives/7: generated tangents".to_owned(),
                format!(
                    "/meshes/0/primitives/8: {skipped} a w isn't ±1, as glTF requires, {generated}"
                ),
                "/meshes/0/primitives/8: generated tangents".to_owned(),
            ]
        );
    }

    /// A sparse accessor's substitutions are applied, over its buffer
    /// view's values, or over zeros if it has none (R5).
    #[test]
    fn sparse_accessors_are_applied() {
        let (mut gltf, position, _) = quad();
        let sparse = |gltf: &mut GltfBuilder, index: u8, value: [f32; 3]| {
            let indices = gltf.data_uri_buffer(&[index]);
            let indices = gltf.buffer_view(indices, 1);
            let values = gltf.data_uri_buffer(bytemuck::cast_slice(&[value]));
            let values = gltf.buffer_view(values, 12);
            json!({
                "count": 1,
                "indices": { "bufferView": indices, "componentType": UNSIGNED_BYTE },
                "values": { "bufferView": values },
            })
        };
        let substitution = sparse(&mut gltf, 2, [5.0, 5.0, 0.0]);
        gltf.set_in("accessors", position, "sparse", substitution);
        let substitution = sparse(&mut gltf, 1, [0.0, 1.0, 0.0]);
        let normal = gltf.push(
            "accessors",
            json!({ "componentType": FLOAT, "count": 4, "type": "VEC3", "sparse": substitution }),
        );
        let imported = import_mesh(
            &mut gltf,
            json!([{ "attributes": { "POSITION": position, "NORMAL": normal }, "mode": 6 }]),
        )
        .unwrap_or_else(|error| panic!("{error}"));
        assert!(imported.report.issues.is_empty(), "{:?}", issues(&imported));
        let vertices = &imported.scene.meshes[0].submeshes[0].vertices;
        assert_eq!(vertices.positions[2], Vec3::new(5.0, 5.0, 0.0));
        assert_eq!(
            vertices.normals,
            [Vec3::ZERO, Vec3::Y, Vec3::ZERO, Vec3::ZERO]
        );
    }

    /// An attribute with neither a buffer view nor a sparse substitution
    /// is all zeros, as glTF defines it, with an RGB colour's alpha 1 and
    /// an RGBA colour's 0, but a NORMAL with no data gets flat normals,
    /// since zeros aren't directions (R5, R6).
    #[test]
    fn attributes_with_no_data_are_zeros() {
        let (mut gltf, position, normal) = quad();
        let no_data = |gltf: &mut GltfBuilder, kind: &str| {
            gltf.push(
                "accessors",
                json!({ "componentType": FLOAT, "count": 4, "type": kind }),
            )
        };
        let no_normal = no_data(&mut gltf, "VEC3");
        let uv = no_data(&mut gltf, "VEC2");
        let rgb = no_data(&mut gltf, "VEC3");
        let rgba = no_data(&mut gltf, "VEC4");
        let imported = import_mesh(
            &mut gltf,
            json!([
                {
                    "attributes": {
                        "POSITION": position, "NORMAL": no_normal, "TEXCOORD_0": uv, "COLOR_0": rgb,
                    },
                    "mode": 6,
                },
                {
                    "attributes": { "POSITION": position, "NORMAL": normal, "COLOR_0": rgba },
                    "mode": 6,
                },
            ]),
        )
        .unwrap_or_else(|error| panic!("{error}"));
        assert_eq!(
            issues(&imported),
            ["/meshes/0/primitives/0: generated flat normals"]
        );
        let submeshes = &imported.scene.meshes[0].submeshes;
        let vertices = &submeshes[0].vertices;
        assert_eq!(vertices.normals, [Vec3::Z; 4]);
        assert_eq!(vertices.uvs, [[Vec2::ZERO; 4]]);
        assert_eq!(vertices.colors, Some(vec![Vec4::W; 4]));
        assert_eq!(submeshes[1].vertices.colors, Some(vec![Vec4::ZERO; 4]));
    }

    /// A primitive whose data can't make triangles is skipped and reported,
    /// including each accessor the `gltf` crate's reader would panic on
    /// (R5, R12).
    #[test]
    fn primitives_that_cant_be_read_are_skipped() {
        type Case = fn(&mut GltfBuilder, usize, usize) -> (Value, String);
        let cases: [Case; 17] = [
            |gltf, position, normal| {
                let indices = gltf.accessor(&[0_u16, 1, 4], UNSIGNED_SHORT, "SCALAR");
                let primitive = json!({ "attributes": { "POSITION": position, "NORMAL": normal }, "indices": indices });
                (
                    primitive,
                    "since its index 2 is 4, and it has 4 vertices".to_owned(),
                )
            },
            |gltf, position, _| {
                let normal = gltf.accessor(&[[0.0_f32, 0.0, 1.0]; 3], FLOAT, "VEC3");
                let primitive = json!({ "attributes": { "POSITION": position, "NORMAL": normal } });
                (
                    primitive,
                    "since its NORMAL has 3 values, but its POSITION has 4".to_owned(),
                )
            },
            |_, position, normal| {
                let primitive = json!({ "attributes": { "POSITION": position, "NORMAL": normal } });
                (
                    primitive,
                    "since its 4 indices aren't a whole number of triangles".to_owned(),
                )
            },
            |gltf, position, normal| {
                let indices = gltf.accessor(&[0_u16, 1], UNSIGNED_SHORT, "SCALAR");
                let primitive = json!({ "attributes": { "POSITION": position, "NORMAL": normal }, "indices": indices, "mode": 5 });
                (primitive, "since it has no triangles".to_owned())
            },
            |gltf, position, _| {
                let normal = gltf.accessor(&[[0_u16, 0, 1]; 4], UNSIGNED_SHORT, "VEC3");
                let primitive = json!({ "attributes": { "POSITION": position, "NORMAL": normal } });
                let reason = format!(
                    "since its NORMAL, /accessors/{normal}, is UNSIGNED_SHORT VEC3, not normalised, which glTF doesn't allow there"
                );
                (primitive, reason)
            },
            |gltf, position, normal| {
                let indices = gltf.accessor(&[0_u16, 1, 2], UNSIGNED_SHORT, "SCALAR");
                gltf.set_in("accessors", indices, "count", json!(0));
                let primitive = json!({ "attributes": { "POSITION": position, "NORMAL": normal }, "indices": indices });
                (
                    primitive,
                    format!("since its index accessor, /accessors/{indices}, has no values"),
                )
            },
            |gltf, position, normal| {
                let indices = gltf.accessor(&[0_u16, 1, 2], UNSIGNED_SHORT, "SCALAR");
                gltf.set_in("accessors", indices, "count", json!(6));
                let primitive = json!({ "attributes": { "POSITION": position, "NORMAL": normal }, "indices": indices });
                let reason = format!(
                    "since its index accessor, /accessors/{indices}, reaches past the end of its buffer view"
                );
                (primitive, reason)
            },
            |gltf, position, _| {
                let normal = gltf.accessor(&[[0.0_f32, 0.0, 1.0]; 4], FLOAT, "VEC3");
                let view = gltf.view_of(normal);
                gltf.set_in("bufferViews", view, "byteStride", json!(4));
                let primitive = json!({ "attributes": { "POSITION": position, "NORMAL": normal } });
                let reason = format!(
                    "since its NORMAL, /accessors/{normal}, has a stride shorter than its values"
                );
                (primitive, reason)
            },
            |gltf, position, normal| {
                let indices = gltf.accessor(&[0_u16, 1, 2], UNSIGNED_SHORT, "SCALAR");
                let view = gltf.view_of(indices);
                gltf.set_in("bufferViews", view, "byteOffset", json!(64));
                let primitive = json!({ "attributes": { "POSITION": position, "NORMAL": normal }, "indices": indices });
                (
                    primitive,
                    "since its index accessor reaches past the end of its buffer".to_owned(),
                )
            },
            |gltf, _, normal| {
                let position = gltf.accessor(
                    &[
                        [f32::NAN, 0.0, 0.0],
                        [1.0, 0.0, 0.0],
                        [0.0, 1.0, 0.0],
                        [1.0, 1.0, 0.0],
                    ],
                    FLOAT,
                    "VEC3",
                );
                gltf.set_in("accessors", position, "min", json!([0.0, 0.0, 0.0]));
                gltf.set_in("accessors", position, "max", json!([1.0, 1.0, 0.0]));
                let indices = gltf.accessor(&[0_u16, 1, 2], UNSIGNED_SHORT, "SCALAR");
                let primitive = json!({ "attributes": { "POSITION": position, "NORMAL": normal }, "indices": indices });
                (primitive, "since a POSITION isn't finite".to_owned())
            },
            |gltf, position, _| {
                let normal = gltf.accessor(
                    &[
                        [0.0_f32, 0.0, 1.0],
                        [f32::INFINITY, 0.0, 1.0],
                        [0.0, 0.0, 1.0],
                        [0.0, 0.0, 1.0],
                    ],
                    FLOAT,
                    "VEC3",
                );
                let indices = gltf.accessor(&[0_u16, 1, 2], UNSIGNED_SHORT, "SCALAR");
                let primitive = json!({ "attributes": { "POSITION": position, "NORMAL": normal }, "indices": indices });
                (primitive, "since a NORMAL isn't finite".to_owned())
            },
            |gltf, position, _| {
                let normal = sparse_only(gltf, &[0.0_f32, 0.0, 1.0], FLOAT, "VEC3", 1 << 62);
                let primitive = json!({ "attributes": { "POSITION": position, "NORMAL": normal } });
                let reason = format!(
                    "since its NORMAL has {} values, but its POSITION has 4",
                    1_u64 << 62
                );
                (primitive, reason)
            },
            |gltf, _, _| {
                let position = sparse_only(gltf, &[0.0_f32, 0.0, 0.0], FLOAT, "VEC3", 1 << 62);
                gltf.set_in("accessors", position, "min", json!([0, 0, 0]));
                gltf.set_in("accessors", position, "max", json!([0, 0, 0]));
                let primitive = json!({ "attributes": { "POSITION": position } });
                let reason = format!(
                    "since its {} vertices are more than 32-bit indices can reach",
                    1_u64 << 62
                );
                (primitive, reason)
            },
            |gltf, position, normal| {
                let indices = sparse_only(gltf, &[0_u16], UNSIGNED_SHORT, "SCALAR", 1 << 62);
                let primitive = json!({ "attributes": { "POSITION": position, "NORMAL": normal }, "indices": indices });
                let reason = format!(
                    "since there isn't the memory for its index accessor's {} values",
                    1_u64 << 62
                );
                (primitive, reason)
            },
            |gltf, _, normal| {
                let position = gltf.push(
                    "accessors",
                    json!({ "componentType": FLOAT, "count": 4, "type": "VEC3", "min": [0, 0, 0], "max": [0, 0, 0] }),
                );
                let primitive = json!({ "attributes": { "POSITION": position, "NORMAL": normal } });
                let reason = format!(
                    "since its POSITION, /accessors/{position}, has no data, so it's all zeros and draws nothing"
                );
                (primitive, reason)
            },
            |gltf, position, normal| {
                let indices = gltf.push(
                    "accessors",
                    json!({ "componentType": UNSIGNED_SHORT, "count": 3, "type": "SCALAR" }),
                );
                let primitive = json!({ "attributes": { "POSITION": position, "NORMAL": normal }, "indices": indices });
                let reason = format!(
                    "since its index accessor, /accessors/{indices}, has no data, so it's all zeros and draws nothing"
                );
                (primitive, reason)
            },
            |_, _, normal| {
                let primitive = json!({ "attributes": { "NORMAL": normal } });
                (primitive, "since it has no POSITION".to_owned())
            },
        ];
        for case in cases {
            let (mut gltf, position, normal) = quad();
            let (primitive, reason) = case(&mut gltf, position, normal);
            let imported = import_mesh(&mut gltf, json!([primitive]))
                .unwrap_or_else(|error| panic!("{error}"));
            assert!(imported.scene.meshes[0].submeshes.is_empty(), "{reason}");
            assert_eq!(
                issues(&imported),
                [format!(
                    "/meshes/0/primitives/0: skipped primitive, {reason}"
                )]
            );
        }
    }

    /// A mesh is converted once, however many nodes place it, and a mesh
    /// no imported node places isn't converted.
    #[test]
    fn meshes_are_converted_once() {
        let (mut gltf, position, normal) = quad();
        let attributes = json!({ "POSITION": position, "NORMAL": normal, });
        gltf.push(
            "meshes",
            json!({ "name": "Unused", "primitives": [{ "attributes": attributes, "mode": 0 }] }),
        );
        gltf.push(
            "meshes",
            json!({ "name": "Shared", "primitives": [{ "attributes": attributes, "mode": 5 }] }),
        );
        gltf.set("nodes", json!([{ "mesh": 1 }, { "mesh": 1 }]));
        gltf.set("scenes", json!([{ "nodes": [0, 1] }]));
        let path = AssetPath::new("mesh.gltf").expect("it's a valid path");
        let mut source = MemorySource::default();
        source.insert(path.clone(), gltf.gltf());
        let imported = import(&source, &path).unwrap_or_else(|error| panic!("{error}"));
        let scene = &imported.scene;
        assert_eq!(scene.meshes.len(), 1);
        assert_eq!(scene.meshes[0].name.as_deref(), Some("Shared"));
        assert_eq!(scene.nodes[0].mesh, Some(MeshId(0)));
        assert_eq!(scene.nodes[1].mesh, Some(MeshId(0)));
        assert!(imported.report.issues.is_empty());
    }
}
