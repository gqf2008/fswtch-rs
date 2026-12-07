// fswtch-apm shim: api/rtp_packet_infos.h
//
// The real RtpPacketInfos is a refcounted container of RtpPacketInfo, whose
// header chain pulls in api/rtp_headers.h and the units library. The vendored
// AGC2/resampler closure only needs `AudioFrame` to declare a `packet_infos_`
// member (it never inspects packet metadata), so this minimal copyable/value
// type stands in. If a future consumer needs packet metadata, vendor the real
// chain (api/rtp_packet_infos.h + api/rtp_packet_info.h + api/rtp_headers.h).

#ifndef API_RTP_PACKET_INFOS_H_
#define API_RTP_PACKET_INFOS_H_

#include <cstddef>
#include <vector>

namespace webrtc {

class RtpPacketInfos {
 public:
  RtpPacketInfos() = default;
  RtpPacketInfos(const RtpPacketInfos&) = default;
  RtpPacketInfos(RtpPacketInfos&&) = default;
  RtpPacketInfos& operator=(const RtpPacketInfos&) = default;
  RtpPacketInfos& operator=(RtpPacketInfos&&) = default;

  bool empty() const { return true; }
  size_t size() const { return 0; }
};

}  // namespace webrtc

#endif  // API_RTP_PACKET_INFOS_H_
