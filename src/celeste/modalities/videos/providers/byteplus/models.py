"""BytePlus models for videos modality."""

from celeste.constraints import Choice, ImageConstraint, ImagesConstraint, Range
from celeste.core import Modality, Operation, Provider
from celeste.mime_types import ImageMimeType
from celeste.models import Model

from ...parameters import VideoParameter

# Supported MIME types for BytePlus image parameters
BYTEPLUS_SUPPORTED_MIME_TYPES = [
    ImageMimeType.JPEG,
    ImageMimeType.PNG,
    ImageMimeType.WEBP,
    ImageMimeType.BMP,
    ImageMimeType.TIFF,
    ImageMimeType.GIF,
]

# Model ids are lowercase with version suffixes (e.g. seedance-1-0-pro-250528);
# console display names differ from API ids.
MODELS: list[Model] = [
    Model(
        id="seedance-1-0-pro-250528",
        provider=Provider.BYTEPLUS,
        operations={Modality.VIDEOS: {Operation.GENERATE}},
        display_name="Seedance 1.0 Pro",
        parameter_constraints={
            VideoParameter.DURATION: Range(min=2, max=12),
            VideoParameter.RESOLUTION: Choice(options=["480p", "720p", "1080p"]),
            VideoParameter.FIRST_FRAME: ImageConstraint(
                supported_mime_types=BYTEPLUS_SUPPORTED_MIME_TYPES,
            ),
            VideoParameter.LAST_FRAME: ImageConstraint(
                supported_mime_types=BYTEPLUS_SUPPORTED_MIME_TYPES,
            ),
        },
    ),
    Model(
        id="seedance-1-0-pro-fast-251015",
        provider=Provider.BYTEPLUS,
        operations={Modality.VIDEOS: {Operation.GENERATE}},
        display_name="Seedance 1.0 Pro Fast",
        parameter_constraints={
            VideoParameter.DURATION: Range(min=2, max=12),
            VideoParameter.RESOLUTION: Choice(options=["480p", "720p", "1080p"]),
            VideoParameter.FIRST_FRAME: ImageConstraint(
                supported_mime_types=BYTEPLUS_SUPPORTED_MIME_TYPES,
            ),
            VideoParameter.LAST_FRAME: ImageConstraint(
                supported_mime_types=BYTEPLUS_SUPPORTED_MIME_TYPES,
            ),
        },
    ),
    Model(
        id="dreamina-seedance-2-0-260128",
        provider=Provider.BYTEPLUS,
        operations={Modality.VIDEOS: {Operation.GENERATE}},
        display_name="Seedance 2.0",
        parameter_constraints={
            VideoParameter.DURATION: Range(min=4, max=15),
            VideoParameter.RESOLUTION: Choice(options=["480p", "720p"]),
            VideoParameter.REFERENCE_IMAGES: ImagesConstraint(
                supported_mime_types=BYTEPLUS_SUPPORTED_MIME_TYPES,
                max_count=9,
            ),
            VideoParameter.FIRST_FRAME: ImageConstraint(
                supported_mime_types=BYTEPLUS_SUPPORTED_MIME_TYPES,
            ),
            VideoParameter.LAST_FRAME: ImageConstraint(
                supported_mime_types=BYTEPLUS_SUPPORTED_MIME_TYPES,
            ),
        },
    ),
    Model(
        id="dreamina-seedance-2-0-fast-260128",
        provider=Provider.BYTEPLUS,
        operations={Modality.VIDEOS: {Operation.GENERATE}},
        display_name="Seedance 2.0 Fast",
        parameter_constraints={
            VideoParameter.DURATION: Range(min=4, max=15),
            VideoParameter.RESOLUTION: Choice(options=["480p", "720p"]),
            VideoParameter.REFERENCE_IMAGES: ImagesConstraint(
                supported_mime_types=BYTEPLUS_SUPPORTED_MIME_TYPES,
                max_count=9,
            ),
            VideoParameter.FIRST_FRAME: ImageConstraint(
                supported_mime_types=BYTEPLUS_SUPPORTED_MIME_TYPES,
            ),
            VideoParameter.LAST_FRAME: ImageConstraint(
                supported_mime_types=BYTEPLUS_SUPPORTED_MIME_TYPES,
            ),
        },
    ),
    Model(
        id="dreamina-seedance-2-0-mini-260615",
        provider=Provider.BYTEPLUS,
        operations={Modality.VIDEOS: {Operation.GENERATE}},
        display_name="Seedance 2.0 Mini",
        parameter_constraints={
            VideoParameter.DURATION: Range(min=4, max=15),
            VideoParameter.RESOLUTION: Choice(options=["480p", "720p"]),
            VideoParameter.REFERENCE_IMAGES: ImagesConstraint(
                supported_mime_types=BYTEPLUS_SUPPORTED_MIME_TYPES,
                max_count=9,
            ),
            VideoParameter.FIRST_FRAME: ImageConstraint(
                supported_mime_types=BYTEPLUS_SUPPORTED_MIME_TYPES,
            ),
            VideoParameter.LAST_FRAME: ImageConstraint(
                supported_mime_types=BYTEPLUS_SUPPORTED_MIME_TYPES,
            ),
        },
    ),
    Model(
        id="dreamina-seedance-2-5-260628",
        provider=Provider.BYTEPLUS,
        operations={Modality.VIDEOS: {Operation.GENERATE}},
        display_name="Seedance 2.5",
        parameter_constraints={
            VideoParameter.DURATION: Range(min=4, max=30, special_values=[-1]),
            VideoParameter.RESOLUTION: Choice(options=["480p", "720p", "1080p"]),
            VideoParameter.REFERENCE_IMAGES: ImagesConstraint(
                supported_mime_types=BYTEPLUS_SUPPORTED_MIME_TYPES,
                max_count=30,
            ),
            VideoParameter.FIRST_FRAME: ImageConstraint(
                supported_mime_types=BYTEPLUS_SUPPORTED_MIME_TYPES,
            ),
            VideoParameter.LAST_FRAME: ImageConstraint(
                supported_mime_types=BYTEPLUS_SUPPORTED_MIME_TYPES,
            ),
        },
    ),
    Model(
        id="dreamina-seedance-2-5-flash-261115",
        provider=Provider.BYTEPLUS,
        operations={Modality.VIDEOS: {Operation.GENERATE}},
        display_name="Seedance 2.5 Flash",
        parameter_constraints={
            VideoParameter.DURATION: Range(min=4, max=30, special_values=[-1]),
            VideoParameter.RESOLUTION: Choice(options=["480p", "720p"]),
            VideoParameter.REFERENCE_IMAGES: ImagesConstraint(
                supported_mime_types=BYTEPLUS_SUPPORTED_MIME_TYPES,
                max_count=10,
            ),
            VideoParameter.FIRST_FRAME: ImageConstraint(
                supported_mime_types=BYTEPLUS_SUPPORTED_MIME_TYPES,
            ),
            VideoParameter.LAST_FRAME: ImageConstraint(
                supported_mime_types=BYTEPLUS_SUPPORTED_MIME_TYPES,
            ),
        },
    ),
    Model(
        id="dreamina-seedance-2-6-261215",
        provider=Provider.BYTEPLUS,
        operations={Modality.VIDEOS: {Operation.GENERATE}},
        display_name="Seedance 2.6",
        parameter_constraints={
            VideoParameter.DURATION: Range(min=4, max=30, special_values=[-1]),
            VideoParameter.RESOLUTION: Choice(options=["720p", "1080p", "4k"]),
            VideoParameter.REFERENCE_IMAGES: ImagesConstraint(
                supported_mime_types=BYTEPLUS_SUPPORTED_MIME_TYPES,
                max_count=30,
            ),
            VideoParameter.FIRST_FRAME: ImageConstraint(
                supported_mime_types=BYTEPLUS_SUPPORTED_MIME_TYPES,
            ),
            VideoParameter.LAST_FRAME: ImageConstraint(
                supported_mime_types=BYTEPLUS_SUPPORTED_MIME_TYPES,
            ),
        },
    ),
    Model(
        id="dreamina-seedance-2-6-flash-261215",
        provider=Provider.BYTEPLUS,
        operations={Modality.VIDEOS: {Operation.GENERATE}},
        display_name="Seedance 2.6 Flash",
        parameter_constraints={
            VideoParameter.DURATION: Range(min=4, max=30, special_values=[-1]),
            VideoParameter.RESOLUTION: Choice(options=["480p", "720p", "1080p"]),
            VideoParameter.REFERENCE_IMAGES: ImagesConstraint(
                supported_mime_types=BYTEPLUS_SUPPORTED_MIME_TYPES,
                max_count=10,
            ),
            VideoParameter.FIRST_FRAME: ImageConstraint(
                supported_mime_types=BYTEPLUS_SUPPORTED_MIME_TYPES,
            ),
            VideoParameter.LAST_FRAME: ImageConstraint(
                supported_mime_types=BYTEPLUS_SUPPORTED_MIME_TYPES,
            ),
        },
    ),
]
