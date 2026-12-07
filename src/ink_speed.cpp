#include "image_front.h"
#include <zlib.h>
#include <atomic>
#include <future>
#include <iomanip>
#include <memory>
#include <sstream>

#define main ipc1_plane_main
#include "ipc1.cpp"
#undef main

namespace {

struct Rect {
  int x, y, w, h;
};

struct Job {
  Rect rect;
  int component;
  V bitstream;
};

constexpr int envelope = 28;
constexpr int flags = 31493, qm = 2, tools = 111;

int cells(int n) { return (n + 63) / 64; }

vector<Job> jobsFor(int w, int h, int nx, int ny) {
  ck(nx >= 1 && nx <= min(4, cells(w)) && ny >= 1 && ny <= min(4, cells(h)));
  auto cut = [](int full, int i, int n) { return min(full, 64 * (cells(full) * i / n)); };
  vector<Job> jobs;
  for (int j = 0; j < ny; ++j) for (int i = 0; i < nx; ++i) {
    int x = cut(w, i, nx), y = cut(h, j, ny);
    jobs.push_back({{x, y, cut(w, i + 1, nx) - x, cut(h, j + 1, ny) - y}, 0, {}});
  }
  for (int component : {1, 2}) jobs.push_back({{0, 0, (w + 1) / 2, (h + 1) / 2}, component, {}});
  return jobs;
}

template<class Work>
void runJobs(vector<Job>& jobs, int n, Work work) {
  atomic<size_t> next{0};
  auto worker = [&] {
    for (size_t k; (k = next.fetch_add(1, memory_order_relaxed)) < jobs.size();)
      // Start both whole chroma planes early. The wire stays in tile order.
      work(jobs[(k + jobs.size() - 2) % jobs.size()]);
  };
  vector<future<void>> pool;
  for (int i = 1; i < min(n, int(jobs.size())); ++i) pool.push_back(async(launch::async, worker));
  worker();
  for (auto& item : pool) item.get();
}

size_t pictureSize(int w, int h, I maxPixels=50000000) {
  ck(w > 0 && h > 0 && w <= 65535 && h <= 65535 && I(w) * h <= maxPixels);
  return 2 * (size_t(w) * h + 2 * size_t((w + 1) / 2) * ((h + 1) / 2));
}

size_t sourcePos(int w, int h, const Job& job, int row) {
  if (job.component == 0) return 2 * (size_t(job.rect.y + row) * w + job.rect.x);
  const size_t cw = (w + 1) / 2, ch = (h + 1) / 2;
  return 2 * (size_t(w) * h + cw * (ch * (job.component - 1) + row));
}

V getPlane(const V& src, int w, int h, const Job& job) {
  const auto& r = job.rect;
  V pixels(2 * size_t(r.w) * r.h);
  for (int j = 0; j < r.h; ++j)
    memcpy(pixels.data() + 2 * size_t(j) * r.w, src.data() + sourcePos(w, h, job, j), 2 * r.w);
  return pixels;
}

void putPlane(V& dst, int w, int h, const Job& job, const V& pixels) {
  const auto& r = job.rect;
  for (int j = 0; j < r.h; ++j)
    memcpy(dst.data() + sourcePos(w, h, job, j), pixels.data() + 2 * size_t(j) * r.w, 2 * r.w);
}

void append(V& out, const V& src) { out.insert(out.end(), src.begin(), src.end()); }

V packFrame(int w, int h, int nx, int ny, const vector<Job>& jobs) {
  const int n = nx * ny;
  V y;
  if (n > 1) {
    y = {uint8_t(nx), uint8_t(ny)};
    for (int i = 0; i < n; ++i) putLE(y, uint32_t(jobs[i].bitstream.size()), 4);
  }
  for (int i = 0; i < n; ++i) append(y, jobs[i].bitstream);
  V out{'I','C','3','S',uint8_t(n == 1 ? 1 : 2),10,1,1};
  putLE(out, w, 2); putLE(out, h, 2);
  for (size_t size : {y.size(), jobs[n].bitstream.size(), jobs[n + 1].bitstream.size()})
    putLE(out, uint32_t(size), 4);
  putLE(out, 0, 4);
  append(out, y);
  append(out, jobs[n].bitstream);
  append(out, jobs[n + 1].bitstream);
  uint32_t crc = ~crc32part(crc32part(~0u, out, 0, 24), out, envelope, out.size());
  for (int k = 0; k < 4; ++k) out[24 + k] = uint8_t(crc >> (8 * k));
  return out;
}

vector<Job> unpackFrame(const V& in, int w, int h) {
  ck(in.size() >= envelope && !memcmp(in.data(), "IC3S", 4) && (in[4] == 1 || in[4] == 2) &&
     in[5] == 10 && in[6] == 1 && in[7] == 1);
  const size_t ny = getLE(in, 12, 4), nu = getLE(in, 16, 4), nv = getLE(in, 20, 4);
  ck(envelope + ny + nu + nv == in.size() && ny > 0 && nu > 0 && nv > 0);
  ck(~crc32part(crc32part(~0u, in, 0, 24), in, envelope, in.size()) == getLE(in, 24, 4));
  const bool tiled = in[4] == 2;
  ck(!tiled || ny >= 2);
  const int nx = tiled ? in[envelope] : 1, nr = tiled ? in[envelope + 1] : 1;
  auto jobs = jobsFor(w, h, nx, nr);
  const int n = nx * nr;
  size_t offset = envelope + (tiled ? 2 + 4 * n : 0);
  ck(offset <= envelope + ny && (!tiled || n > 1));
  auto take = [&](Job& job, size_t size, size_t end) {
    ck(size > 0 && offset <= end && size <= end - offset);
    job.bitstream.assign(in.begin() + offset, in.begin() + offset + size);
    offset += size;
  };
  for (int i = 0; i < n; ++i)
    take(jobs[i], tiled ? getLE(in, envelope + 2 + 4 * i, 4) : ny, envelope + ny);
  ck(offset == envelope + ny);
  take(jobs[n], nu, envelope + ny + nu);
  take(jobs[n + 1], nv, in.size());
  return jobs;
}

int quantizer(int q, int component, bool finerChroma) {
  if (component == 1) return max(1, finerChroma ? (4 * q + 3) / 6 : (8 * q + 3) / 6);
  if (component == 2) return max(1, finerChroma ? (18 * q + 16) / 32 : (18 * q + 8) / 16);
  return q;
}

#include "fast_rd_filter.inc"
#include "preset.inc"
#include "encode.inc"
#include "project_codec.inc"

V decodeFrame(const V& packet, int workers, InkLayout& layout, V& icc) {
  if (packet.size()>=18 && !memcmp(packet.data(),"IPF1",4)) {
    int w=getLE(packet,4,2),h=getLE(packet,6,2); layout=yuvLayout(w,h);
    return projectFrame(w,h,getLE(packet,8,2),packet,false);
  }
  if (packet.size()>=4 && !memcmp(packet.data(),"ICL1",4)) return unpackLossless(packet,layout,icc);
  FilterTable table{};
  const bool filtered=packet.size()>=4 && !memcmp(packet.data(),"ICR1",4);
  V inner;
  if (filtered) inner=readFiltered(packet,table);
  const V& stream=filtered ? inner : packet;
  ck(workers >= 1 && workers <= 32);
  ck(stream.size()>=envelope);
  const int w = int(getLE(stream, 8, 2)), h = int(getLE(stream, 10, 2));
  V recon(pictureSize(w, h));
  auto jobs = unpackFrame(stream, w, h);
  runJobs(jobs, workers, [&](Job& job) {
    const auto hdr = readHeader(job.bitstream);
    const bool luma = job.component == 0;
    ck(hdr.version == (luma ? 15 : 3) && hdr.d == 10 && hdr.f == flags && hdr.tools == tools &&
       hdr.qm == qm && hdr.w == job.rect.w && hdr.h == job.rect.h && !hdr.tagged);
    Pic p(hdr.w, hdr.h, hdr.d, hdr.q, hdr.f, hdr.qm, false,
          V(job.bitstream.begin() + hdr.size, job.bitstream.end()), hdr.tools, hdr.qmProfile);
    p.hier15=!memcmp(job.bitstream.data(),"HP15",4);
    ck(!p.hier15 || luma);
    p.run();
    putPlane(recon, w, h, job, p.pixels());
  });
  layout=yuvLayout(w,h);
  return filtered ? applyFilter(recon,w,h,table) : std::move(recon);
}

void decode(char** arg) {
  InkLayout layout{};
  V icc;
  saveFile(arg[2],decodeFrame(loadFile(arg[1]),stoi(arg[0]),layout,icc));
}

static void batchFine(const std::string& mode, const char* manifest, bool rgb) {
  ck(mode == "cpu" || mode == "d3d11" || mode == "d3d12");
  const bool pipe = strcmp(manifest,"-") == 0;
  std::ifstream file;
  if (!pipe) { file.open(manifest); ck(file.good()); }
  std::istream& input = pipe ? std::cin : static_cast<std::istream&>(file);
  if (pipe && rgb && mode != "cpu") {
    const auto start = FrameClock::now();
    warmD3d(mode);
    batchWarmMs = msSince(start);
  }
  for (std::string line; std::getline(input, line);) {
    if (line.empty()) continue;
    std::istringstream row(line);
    std::array<std::string, 9> values;
    std::array<char*, 9> params;
    for (size_t i = 0; i < params.size(); ++i) {
      ck(bool(row >> std::quoted(values[i])));
      params[i] = values[i].data();
    }
    row >> std::ws;
    ck(row.eof());
    encode(params.data(), true, mode, rgb);
    std::cout.flush();
  }
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const string command = argc > 1 ? argv[1] : "";
    if (argc==7 && command=="enc-frappe") { saveFile(argv[6],projectFrame(stoi(argv[2]),stoi(argv[3]),stoi(argv[4]),loadFile(argv[5]),true)); }
    else if (argc == 11 && (command == "enc" || command == "enc-fine")) encode(argv + 2, command == "enc-fine");
    else if (argc == 11 && (command == "enc-fine-d3d11" || command == "enc-fine-d3d12"))
      encode(argv+2, true, command.substr(9));
    else if (argc == 11 && (command == "enc-rgbx" || command == "enc-rgbx-d3d11" || command == "enc-rgbx-d3d12"))
      encode(argv+2, true, command == "enc-rgbx" ? "cpu" : command.substr(9), true);
    else if (argc == 4 && (command == "batch-fine" || command == "batch-rgbx")) batchFine(argv[2],argv[3],command == "batch-rgbx");
    else if (argc == 6 && command == "split-rgbx") splitRgbFile(argv+2);
    else if (argc == 5 && command == "dec") decode(argv + 2);
    else throw runtime_error("enc|enc-fine[-d3d11|-d3d12]|enc-rgbx[-d3d11|-d3d12] W H Q workers grid speed input.yuv stream.ic3s recon.yuv | dec workers stream.ic3s output.yuv | batch-fine|batch-rgbx cpu|d3d11|d3d12 manifest|- | split-rgbx W H input.rgbx output.yuv");
    return 0;
  } catch (const exception& error) {
    cerr << error.what() << '\n';
    return 1;
  }
}
