# GaussianSplatsChunks as gaussian_splatting_transport's compressed plugin
# sends it on <topic>/compressed. The fields have GaussianSplatsChunks'
# meaning; each chunk is encoded on its own.

std_msgs/Header header
uint64 session
uint64 revision
uint32 revision_chunks
bool snapshot
uint64[] ids
CompressedGaussianSplats[] chunks
uint64[] removed_ids
